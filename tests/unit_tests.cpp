#include "alignment/alignment.h"
#include "frontend/frontend.h"
#include "core/image.h"
#include "core/image_ops.h"
#include "core/runtime.h"
#include "gpu/device.h"
#include "gpu/inference.h"
#include "geometry/camera.h"
#include "geometry/dynamic_las_filter.h"
#include "geometry/las_warp.h"
#include "geometry/model.h"
#include "geometry/monocular.h"
#include "geometry/photometric.h"
#include "geometry/photometric_internal.h"
#include "geometry/solvers.h"
#include "geometry/static_masks_internal.h"
#include "geometry/supervision.h"
#include "gpu/supervision_kernels.h"
#include "io/cache.h"
#include "io/colmap.h"
#include "io/crop.h"
#include "io/las.h"
#include "io/scene.h"
#include "io/scene_bundle.h"
#include "sfm/global_sfm.h"
#include "sfm/gpu_ba.h"
#include "sfm/optimization.h"
#include "sfm/rig.h"
#include "sfm/sfm_internal.h"
#include "sfm/structure.h"
#ifdef ERROR
#undef ERROR
#endif
#include <ceres/ceres.h>
#include "sfm/shutter.h"
#include "sfm/shutter_internal.h"
#include "../dependencies/ceres_explicit_schur_precond.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace geosun {
namespace {

void Require(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

template <class A, class B>
void RequireNear(const A& a, const B& b, double tol, const std::string& msg) {
  const double err = (a - b).norm();
  if (!(err <= tol)) {
    std::ostringstream oss;
    oss << msg << " (err=" << err << " > tol=" << tol << ")";
    throw std::runtime_error(oss.str());
  }
}

void RequireNearScalar(double a, double b, double tol, const std::string& msg) {
  const double err = std::abs(a - b);
  if (!(err <= tol)) {
    std::ostringstream oss;
    oss << msg << " (got=" << a << ", expected=" << b << ", err=" << err << " > tol=" << tol << ")";
    throw std::runtime_error(oss.str());
  }
}

Camera MakeFisheyeCamera(uint32_t id) {
  Camera cam;
  cam.label = id == 0 ? "L" : "R";
  cam.width = 3600;
  cam.height = 3600;
  cam.params = {1120.0 + 15.0 * id, 1120.0 + 15.0 * id, 1795.0 + 6.0 * id, 1804.0 - 5.0 * id,
                0.04, -0.015, 0.002, -0.0003};
  cam.principal_offset = {0.0, 0.0};
  return cam;
}

void TestCameraKB8ProjectRayAndJacobian() {
  const Camera cam = MakeFisheyeCamera(0);
  const double r_fov = cam.Radius(190.0);
  Require(std::isfinite(r_fov) && r_fov > 1.0, "Camera::Radius(190) should be positive finite");

  const std::vector<Eigen::Vector3d> dirs = {
      {0.0, 0.0, 4.0},
      {0.2, -0.15, 2.5},
      {-1.4, 1.1, 1.8},
      {2.2, 1.7, 0.35},
  };
  constexpr double h = 1e-6;
  for (const auto& v : dirs) {
    const Eigen::Vector2d px = cam.Project(v);
    const Eigen::Vector3d ray = cam.Ray(px);
    RequireNear(ray, v.normalized(), 1e-9, "Ray(Project(v)) roundtrip failed");

    const Eigen::Matrix<double, 2, 3> j = cam.ProjectionJacobian(v);
    for (int col = 0; col < 3; ++col) {
      Eigen::Vector3d dv = Eigen::Vector3d::Zero();
      dv[col] = h;
      const Eigen::Vector2d fd = (cam.Project(v + dv) - cam.Project(v - dv)) / (2.0 * h);
      RequireNear(j.col(col), fd, 1e-6, "ProjectionJacobian finite difference mismatch");
    }
  }
}

void TestSO3RodriguesAndLeftJacobian() {
  const std::vector<Eigen::Vector3d> vectors = {
      {0.0, 0.0, 0.0},
      {3e-5, -4e-5, 2e-5},
      {0.99e-4, 0.0, 0.0},
      {1.01e-4, 0.0, 0.0},
      {0.08, -0.12, 0.05},
      {-0.35, 0.22, -0.18},
  };
  constexpr double h = 1e-7;
  for (const auto& w : vectors) {
    const Eigen::Matrix3d R = RodriguesMatrix(w);
    RequireNear(R * R.transpose(), Eigen::Matrix3d::Identity(), 1e-12, "SO3 orthogonality failed");
    RequireNearScalar(R.determinant(), 1.0, 1e-12, "SO3 determinant failed");

    const Eigen::Matrix3d Jl = LeftJacobianSO3(w);
    for (int col = 0; col < 3; ++col) {
      Eigen::Vector3d dw = Eigen::Vector3d::Zero();
      dw[col] = h;
      // Right-hand tangent check: Exp(w + dw) * Exp(w)^T ≈ I + [Jl(w) dw]x
      const Eigen::Matrix3d delta = RodriguesMatrix(w + dw) * R.transpose();
      const Eigen::Vector3d dvec(delta(2, 1) - delta(1, 2), delta(0, 2) - delta(2, 0),
                                 delta(1, 0) - delta(0, 1));
      RequireNear(0.5 * dvec / h, Jl.col(col), 1e-6, "LeftJacobianSO3 finite difference mismatch");
    }
  }
  const Eigen::Matrix3d R_lo = RodriguesMatrix({0.9999e-4, 0.0, 0.0});
  const Eigen::Matrix3d R_hi = RodriguesMatrix({1.0001e-4, 0.0, 0.0});
  RequireNear(R_lo, R_hi, 1e-7, "RodriguesMatrix continuity across theta=1e-4");
  const Eigen::Matrix3d J_lo = LeftJacobianSO3({0.9999e-4, 0.0, 0.0});
  const Eigen::Matrix3d J_hi = LeftJacobianSO3({1.0001e-4, 0.0, 0.0});
  RequireNear(J_lo, J_hi, 1e-7, "LeftJacobianSO3 continuity across theta=1e-4");
}

void TestShutterMotionRoundtripAndSyntheticBA() {
  const Camera cam0 = MakeFisheyeCamera(0);
  const Camera cam1 = MakeFisheyeCamera(1);
  ShutterMotion gt_motion;
  gt_motion.axis = 1;
  gt_motion.readout = {0.032, -0.032};
  const size_t n_frames = 6;
  const size_t n_images = n_frames * 2;
  gt_motion.rotation.resize(n_images);
  gt_motion.velocity.resize(n_images);

  Pose gt_rig;
  gt_rig.Set(Eigen::Quaterniond(Eigen::AngleAxisd(0.05, Eigen::Vector3d(0.2, 0.9, 0.3).normalized())),
             Eigen::Vector3d(0.11, -0.02, 0.01));

  std::vector<Eigen::Vector3d> nav(n_images), imu_omega(n_images);
  std::vector<RigFrame> frames;
  Reconstruction model;
  model.cameras = {cam0, cam1};
  model.images.resize(n_images);
  for (size_t f = 0; f < n_frames; ++f) {
    const double t = double(f) * 0.8;
    const Eigen::Vector3d body_c(t * 1.4, 0.3 * std::sin(t), 0.15 * std::cos(0.7 * t));
    const Eigen::Quaterniond q_l(
        Eigen::AngleAxisd(0.25 * std::sin(0.6 * t), Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(0.12 * std::cos(0.5 * t), Eigen::Vector3d::UnitX()));
    const uint32_t l = uint32_t(2 * f), r = uint32_t(2 * f + 1);
    model.images[l].camera = 0;
    model.images[l].registered = true;
    model.images[l].pose.Set(q_l, -(q_l * body_c));
    model.images[r].camera = 1;
    model.images[r].registered = true;
    model.images[r].pose.Set((gt_rig.Rotation() * q_l).normalized(),
                             gt_rig.Rotation() * (-(q_l * body_c)) + gt_rig.Translation());

    nav[l] = model.images[l].pose.Center();
    nav[r] = model.images[r].pose.Center();

    const Eigen::Vector3d omega_w(0.35 * std::cos(0.8 * f + 0.1), 0.50 * std::sin(0.9 * f + 0.4),
                                  -0.25 * std::sin(1.1 * f));
    const Eigen::Vector3d v_w(1.4, 0.2 * std::cos(t), -0.1 * std::sin(t));
    imu_omega[l] = omega_w;
    imu_omega[r] = omega_w;
    gt_motion.rotation[l] = gt_motion.readout[0] * (model.images[l].pose.Rotation() * omega_w);
    gt_motion.rotation[r] = gt_motion.readout[1] * (model.images[r].pose.Rotation() * omega_w);
    gt_motion.velocity[l] = model.images[l].pose.Rotation() * v_w;
    gt_motion.velocity[r] = model.images[r].pose.Rotation() * v_w;
    frames.push_back({l, r, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
  }

  // Roundtrip check of ShutterMotion::Apply and Reference.
  const Eigen::Vector3d sample_v(1.2, -0.7, 5.4);
  const Eigen::Vector3d moved = gt_motion.Apply(0, 0, 0.35, sample_v);
  const Eigen::Vector3d recovered = gt_motion.Reference(0, 0, 0.35, moved);
  RequireNear(recovered, sample_v, 1e-11, "ShutterMotion::Apply/Reference roundtrip failed");

  std::mt19937 rng(42);
  std::uniform_real_distribution<double> uxy(-6.0, 6.0), uz(3.5, 11.0);
  for (int k = 0; k < 70; ++k) {
    ModelPoint pt;
    pt.xyz = {uxy(rng) + 3.5, uxy(rng), uz(rng)};
    for (uint32_t i = 0; i < n_images; ++i) {
      const Eigen::Vector3d v_ref = model.images[i].pose.Apply(pt.xyz);
      if (v_ref.z() <= 1.0)
        continue;
      const auto& cam = model.cameras[model.images[i].camera];
      Eigen::Vector2d px = cam.Project(v_ref);
      for (int it = 0; it < 6; ++it) {
        const double s = gt_motion.Fraction(cam, px);
        px = cam.Project(gt_motion.Apply(i, model.images[i].camera, s, v_ref));
      }
      if (px.x() >= 200 && px.x() <= 3400 && px.y() >= 200 && px.y() <= 3400) {
        const uint32_t fid = uint32_t(model.images[i].pixels.size());
        model.images[i].pixels.push_back(px);
        model.images[i].points.push_back(model.points.size());
        pt.track.push_back({i, fid});
      }
    }
    if (pt.track.size() >= 3)
      model.points.push_back(std::move(pt));
    else
      for (const auto& o : pt.track)
        model.images[o.image].points.pop_back(), model.images[o.image].pixels.pop_back();
  }
  Require(model.points.size() >= 30, "Synthetic scene generated too few tracks");

  // Perturb readout time and per-image readout rotation, then solve with custom per-lens IMU sigma.
  ShutterMotion solve_motion = gt_motion;
  solve_motion.readout = {0.0, 0.0};
  solve_motion.rotation.assign(n_images, Eigen::Vector3d::Zero());
  std::set<uint64_t> selected;
  for (uint64_t pid = 0; pid < model.points.size(); ++pid) {
    selected.insert(pid);
    model.points[pid].xyz += Eigen::Vector3d(0.02, -0.015, 0.025);
  }
  const std::array<double, 2> custom_sigma{0.05 * Pi / 180.0, 0.05 * Pi / 180.0};
  OptimizationOptions ba_opt;
  ba_opt.workers = 2;
  ba_opt.iterations = 60;
  ba_opt.navigation = nav;
  ba_opt.selected_points = selected;
  ba_opt.shutter = &solve_motion;
  ba_opt.frames = frames;
  ba_opt.imu_omega = imu_omega;
  ba_opt.imu_shutter_sigma = custom_sigma;
  const Json opt = Optimize(model, {cam0, cam1}, "fixed", ba_opt);
  Require(opt.at("converged").get<bool>(), "Synthetic shutter BA did not converge");
  Require(opt.at("final_cost").get<double>() < 10.0, "Synthetic shutter BA final_cost too high");
  RequireNearScalar(solve_motion.readout[0], gt_motion.readout[0], 5e-4,
                    "Recovered readout[0] drifted");
  RequireNearScalar(solve_motion.readout[1], gt_motion.readout[1], 5e-4,
                    "Recovered readout[1] drifted");
  RequireNearScalar(std::abs(solve_motion.readout[0]), std::abs(solve_motion.readout[1]), 2e-4,
                    "Opposite-sign equal readout duration split drifted");
  for (uint32_t i = 0; i < n_images; ++i) {
    RequireNear(solve_motion.rotation[i], gt_motion.rotation[i], 1e-3,
                "Recovered shutter rotation drifted");
  }
}

void TestRefineTrackPointDampingAndNearParallel() {
  const Camera cam = MakeFisheyeCamera(0);
  Reconstruction model;
  model.cameras = {cam, cam};
  model.images.resize(2);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());
  model.images[1].camera = 0;
  model.images[1].registered = true;
  model.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-1.0, 0.0, 0.0));

  const Eigen::Vector3d gt(0.4, -0.3, 4.0);
  model.images[0].pixels.push_back(cam.Project(model.images[0].pose.Apply(gt)));
  model.images[1].pixels.push_back(cam.Project(model.images[1].pose.Apply(gt)));
  Eigen::Vector3d p = gt + Eigen::Vector3d(0.08, -0.05, 0.12);
  const std::vector<Observation> track = {{0, 0}, {1, 0}};
  RefinePoint(model, track, p);
  RequireNear(p, gt, 1e-8, "RefinePoint failed to converge on well-conditioned track");

  // Near-parallel degenerate case: baseline is 1e-7 m and identical rays; damping must prevent blow-up.
  Reconstruction degen;
  degen.cameras = {cam, cam};
  degen.images.resize(2);
  degen.images[0].camera = 0;
  degen.images[0].registered = true;
  degen.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());
  degen.images[1].camera = 0;
  degen.images[1].registered = true;
  degen.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-1e-7, 0.0, 0.0));
  const Eigen::Vector2d px = cam.Project({0.0, 0.0, 10.0});
  degen.images[0].pixels.push_back(px);
  degen.images[1].pixels.push_back(px);
  Eigen::Vector3d pd(0.0, 0.0, 10.0);
  RefinePoint(degen, track, pd);
  Require(pd.allFinite() && pd.norm() < 1e4,
          "RefinePoint blew up on near-parallel degenerate track");
}

void TestRigExtrinsicSyncAndAsyncWithOutliers() {
  Pose gt_rig;
  gt_rig.Set(Eigen::Quaterniond(Eigen::AngleAxisd(0.18, Eigen::Vector3d(0.3, -0.8, 0.5).normalized())),
             Eigen::Vector3d(0.12, -0.03, 0.02));

  Reconstruction model;
  const size_t n_frames = 20;
  model.images.resize(n_frames * 2);
  std::vector<RigFrame> frames;
  for (size_t f = 0; f < n_frames; ++f) {
    const uint32_t l = uint32_t(2 * f), r = uint32_t(2 * f + 1);
    const Eigen::Quaterniond ql(
        Eigen::AngleAxisd(0.2 * double(f), Eigen::Vector3d(0.1, 1.0, 0.2).normalized()));
    const Eigen::Vector3d tl(0.5 * double(f), -0.2 * std::sin(double(f)), 1.0);
    const Eigen::Quaterniond dR(
        Eigen::AngleAxisd(0.04, Eigen::Vector3d(-0.2, 0.9, 0.1).normalized()));
    const Eigen::Vector3d dt(0.05, -0.01, 0.02);
    model.images[l].registered = true;
    model.images[l].pose.Set(ql, tl);

    const Eigen::Quaterniond q_lt = (ql * dR).normalized();
    const Eigen::Vector3d c_lt = model.images[l].pose.Center() - dt;
    const Eigen::Quaterniond q_r = (gt_rig.Rotation() * q_lt).normalized();
    const Eigen::Vector3d c_r = c_lt - q_r.conjugate() * gt_rig.Translation();
    Pose pr;
    pr.Set(q_r, -(q_r * c_r));
    if (f == 3 || f == 11 || f == 17) {
      // Inject 15% severe outliers.
      pr.Set((pr.Rotation() * Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ())).normalized(),
             pr.Translation() + Eigen::Vector3d(1.5, -0.8, 0.3));
    }
    model.images[r].registered = true;
    model.images[r].pose = pr;
    frames.push_back({l, r, 0.055, false, dR, dt});
  }
  Pose solved;
  Require(RigExtrinsic(model, frames, solved), "RigExtrinsic failed with 15% outliers");
  RequireNearScalar(solved.Rotation().angularDistance(gt_rig.Rotation()), 0.0, 1e-6,
                    "RigExtrinsic rotation recovery error");
  RequireNear(solved.Translation(), gt_rig.Translation(), 1e-6,
              "RigExtrinsic translation recovery error");

  // Wide-scatter consensus annealing (Review Important #6): 8 symmetric frames spaced by 3.5 cm
  // and 0.65 deg around gt_rig have at most 3 frames inside any 5 cm ball (< 4, forcing wide_init)
  // and only 2 frames inside the final 5 cm gate (< 4, exercising the have_valid retention guard).
  Reconstruction wide_model = model;
  std::vector<RigFrame> wide_frames;
  for (size_t f = 0; f < 8; ++f) {
    const uint32_t l = uint32_t(2 * f), r = uint32_t(2 * f + 1);
    const double s = double(f) - 3.5;
    const Eigen::Quaterniond ql = wide_model.images[l].pose.Rotation();
    const Eigen::Quaterniond q_pert(
        Eigen::AngleAxisd(s * 0.65 * Pi / 180.0, Eigen::Vector3d::UnitY()));
    const Eigen::Quaterniond q_r = (q_pert * gt_rig.Rotation() * ql).normalized();
    const Eigen::Vector3d t_off(s * 0.035, 0.0, 0.0);
    const Eigen::Vector3d c_r =
        wide_model.images[l].pose.Center() - q_r.conjugate() * (gt_rig.Translation() + t_off);
    wide_model.images[r].pose.Set(q_r, -(q_r * c_r));
    wide_frames.push_back(
        {l, r, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
  }
  Pose wide_solved;
  Require(RigExtrinsic(wide_model, wide_frames, wide_solved),
          "RigExtrinsic must retain annealed wide consensus instead of dropping to false");
  Require(wide_solved.Rotation().angularDistance(gt_rig.Rotation()) * 180.0 / Pi < 0.2,
          "Wide-consensus RigExtrinsic rotation error too large");
  Require((wide_solved.Translation() - gt_rig.Translation()).norm() < 0.01,
          "Wide-consensus RigExtrinsic translation error too large");
}

void TestShutterMotionJsonRoundtrip() {
  Reconstruction model;
  model.images.resize(2);
  model.images[0].registered = true;
  model.images[1].registered = true;

  ShutterMotion motion;
  motion.axis = 1;
  motion.readout = {0.025, -0.024};
  motion.rotation = {{0.01, -0.02, 0.005}, {-0.015, 0.022, -0.003}};
  motion.velocity = {{1.2, -0.3, 0.1}, {1.18, -0.28, 0.09}};

  const Json j = MotionToJson(motion, model);
  const ShutterMotion back = MotionFromJson(j, model.images.size());
  Require(back.axis == motion.axis, "MotionFromJson axis mismatch");
  RequireNearScalar(back.readout[0], motion.readout[0], 1e-12, "MotionFromJson readout[0]");
  RequireNearScalar(back.readout[1], motion.readout[1], 1e-12, "MotionFromJson readout[1]");
  for (size_t i = 0; i < 2; ++i) {
    RequireNear(back.rotation[i], motion.rotation[i], 1e-12, "MotionFromJson rotation");
    RequireNear(back.velocity[i], motion.velocity[i], 1e-12, "MotionFromJson velocity");
  }

  Json bad = j;
  bad["readout_s"] = {0.09, 0.0};
  bool threw = false;
  try {
    (void)MotionFromJson(bad, model.images.size());
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Require(threw, "MotionFromJson must reject out-of-bounds readout_s");
}

struct TempDirGuard {
  fs::path path;
  explicit TempDirGuard(const std::string& tag) {
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    path = fs::temp_directory_path() / ("geosunpre_ut_" + tag + "_" + std::to_string(tick));
    fs::create_directories(path);
  }
  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void TestCoreImageCodecJpegPng16BitRoundtrip() {
  Image img = Image::Create(5, 4, 3, PixelType::U8, true);
  Require(!img.Empty(), "Image::Create should produce non-empty image");
  Require(img.RowBytes() == 15, "RowBytes mismatch");
  Require(img.ByteSize() == 60, "ByteSize mismatch");
  for (int y = 0; y < img.height; ++y)
    for (int x = 0; x < img.width; ++x)
      for (int c = 0; c < img.channels; ++c)
        img.At<uint8_t>(y, x, c) = uint8_t((y * 17 + x * 7 + c * 3) & 0xFF);

  const ImageView view = img;
  Require(!view.Empty() && view.ByteSize() == 60, "ImageView metadata mismatch");
  Require(view.Row<uint8_t>(2)[3 * 3 + 1] == img.At<uint8_t>(2, 3, 1),
          "ImageView::Row content mismatch");

  TempDirGuard tmp("codecs");

  // 1) Lossless 8-bit grayscale PNG roundtrip.
  Image png_u8 = Image::Create(13, 9, 1, PixelType::U8, false);
  for (int y = 0; y < png_u8.height; ++y)
    for (int x = 0; x < png_u8.width; ++x)
      png_u8.At<uint8_t>(y, x) = uint8_t((y * 29 + x * 11) & 0xFF);
  const fs::path png_u8_path = tmp.path / "u8_gray.png";
  WriteImage(png_u8_path, png_u8, 1);
  const Image png_u8_back = ReadImage(png_u8_path, ImageReadMode::Gray);
  Require(png_u8_back.width == 13 && png_u8_back.height == 9 && png_u8_back.channels == 1 &&
              png_u8_back.type == PixelType::U8 && png_u8_back.bytes == png_u8.bytes,
          "U8 grayscale PNG roundtrip mismatch");

  // 2) Lossless 8-bit BGR PNG roundtrip.
  const fs::path png_bgr_path = tmp.path / "u8_bgr.png";
  WriteImage(png_bgr_path, img, 1);
  const Image png_bgr_back = ReadImage(png_bgr_path, ImageReadMode::Color);
  Require(png_bgr_back.width == 5 && png_bgr_back.height == 4 && png_bgr_back.channels == 3 &&
              png_bgr_back.type == PixelType::U8 && png_bgr_back.bytes == img.bytes,
          "U8 BGR PNG roundtrip mismatch");

  // 3) Lossless 16-bit grayscale PNG roundtrip (high + low bytes).
  Image png_u16 = Image::Create(11, 7, 1, PixelType::U16, false);
  for (int y = 0; y < png_u16.height; ++y)
    for (int x = 0; x < png_u16.width; ++x)
      png_u16.At<uint16_t>(y, x) = uint16_t(1000 + y * 307 + x * 509);
  const fs::path png_u16_path = tmp.path / "u16_gray.png";
  WriteImage(png_u16_path, png_u16, 1);
  const Image png_u16_back = ReadImage(png_u16_path, ImageReadMode::Unchanged);
  Require(png_u16_back.width == 11 && png_u16_back.height == 7 && png_u16_back.channels == 1 &&
              png_u16_back.type == PixelType::U16 && png_u16_back.bytes == png_u16.bytes,
          "U16 grayscale PNG roundtrip mismatch");

  // 4) JPEG Color / Gray / ColorHalf / ColorQuarter roundtrip.
  Image jpg_src = Image::Create(64, 48, 3, PixelType::U8, false);
  for (int y = 0; y < jpg_src.height; ++y)
    for (int x = 0; x < jpg_src.width; ++x) {
      jpg_src.At<uint8_t>(y, x, 0) = uint8_t(30 + (x * 180) / jpg_src.width);
      jpg_src.At<uint8_t>(y, x, 1) = uint8_t(40 + (y * 170) / jpg_src.height);
      jpg_src.At<uint8_t>(y, x, 2) = uint8_t(200 - (x * 120) / jpg_src.width);
    }
  const fs::path jpg_path = tmp.path / "grad.jpg";
  WriteImage(jpg_path, jpg_src);
  const Image jpg_color = ReadImage(jpg_path, ImageReadMode::Color);
  Require(jpg_color.width == 64 && jpg_color.height == 48 && jpg_color.channels == 3,
          "JPEG Color decode dimensions mismatch");
  for (int c = 0; c < 3; ++c) {
    const int diff = std::abs(int(jpg_color.At<uint8_t>(24, 32, c)) -
                              int(jpg_src.At<uint8_t>(24, 32, c)));
    Require(diff <= 8, "JPEG Color decode intensity drifted too far on smooth gradient");
  }
  const Image jpg_gray = ReadImage(jpg_path, ImageReadMode::Gray);
  Require(jpg_gray.width == 64 && jpg_gray.height == 48 && jpg_gray.channels == 1,
          "JPEG Gray decode dimensions mismatch");
  const Image jpg_half = ReadImage(jpg_path, ImageReadMode::ColorHalf);
  Require(jpg_half.width == 32 && jpg_half.height == 24 && jpg_half.channels == 3,
          "JPEG ColorHalf decode dimensions mismatch");
  const Image jpg_quarter = ReadImage(jpg_path, ImageReadMode::ColorQuarter);
  Require(jpg_quarter.width == 16 && jpg_quarter.height == 12 && jpg_quarter.channels == 3,
          "JPEG ColorQuarter decode dimensions mismatch");
}

void TestCoreImageOpsResizeMorphCcBoxSobelDistance() {
  // Resize Nearest / Linear / Area
  Image ramp = Image::Create(8, 8, 1, PixelType::U8, false);
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 8; ++x)
      ramp.At<uint8_t>(y, x) = uint8_t(x >= 4 ? 200 : 40);
  const Image r_area = Resize(ramp, 2, 2, ResizeMode::Area);
  Require(r_area.At<uint8_t>(0, 0) == 40 && r_area.At<uint8_t>(0, 1) == 200,
          "Resize Area block average mismatch");
  const Image r_near = Resize(r_area, 4, 4, ResizeMode::Nearest);
  Require(r_near.At<uint8_t>(0, 1) == 40 && r_near.At<uint8_t>(0, 2) == 200,
          "Resize Nearest upsample mismatch");
  Image pair = Image::Create(2, 1, 1, PixelType::F32, false);
  pair.At<float>(0, 0) = 0.0f;
  pair.At<float>(0, 1) = 4.0f;
  const Image pair_lin = Resize(pair, 4, 1, ResizeMode::Linear);
  RequireNearScalar(pair_lin.At<float>(0, 1), 1.0, 1e-5, "Resize Linear x=1");
  RequireNearScalar(pair_lin.At<float>(0, 2), 3.0, 1e-5, "Resize Linear x=2");

  // Erode / Dilate / MorphClose (Rect & Ellipse + Constant border)
  Image rect_src = Image::Create(7, 7, 1, PixelType::U8, true);
  for (int y = 2; y <= 4; ++y)
    for (int x = 2; x <= 4; ++x)
      rect_src.At<uint8_t>(y, x) = 255;
  rect_src.At<uint8_t>(3, 3) = 0;
  const Image closed = MorphClose(rect_src, 3, 3, MorphShape::Rect);
  Require(closed.At<uint8_t>(3, 3) == 255 && closed.At<uint8_t>(0, 0) == 0,
          "MorphClose Rect failed to fill single interior hole");
  const Image edge_one = Image::Create(3, 3, 1, PixelType::U8, false);
  Image ones = edge_one;
  std::fill(ones.bytes.begin(), ones.bytes.end(), uint8_t{255});
  const Image eroded_const = Erode(ones, 3, 3, MorphShape::Ellipse, BorderMode::Constant, 0.0);
  Require(eroded_const.At<uint8_t>(0, 0) == 0 && eroded_const.At<uint8_t>(1, 1) == 255,
          "Erode Ellipse Constant border mismatch");
  Image dot7 = Image::Create(7, 7, 1, PixelType::U8, true);
  dot7.At<uint8_t>(3, 3) = 255;
  const Image ell5 = Dilate(dot7, 5, 5, MorphShape::Ellipse);
  Require(CountNonZero(ell5) == 17 && ell5.At<uint8_t>(1, 3) == 255 && ell5.At<uint8_t>(2, 1) == 255 &&
              ell5.At<uint8_t>(1, 2) == 0,
          "Dilate 5x5 Ellipse shape must match 1-5-5-5-1 (17 pixels)");

  // ConnectedComponentsWithStats (4-conn vs 8-conn)
  Image diag = Image::Create(4, 4, 1, PixelType::U8, true);
  diag.At<uint8_t>(1, 1) = 255;
  diag.At<uint8_t>(2, 2) = 255;
  const ConnectedComponents cc8 = ConnectedComponentsWithStats(diag, 8);
  const ConnectedComponents cc4 = ConnectedComponentsWithStats(diag, 4);
  Require(cc8.count == 2 && cc8.stats[1].area == 2, "8-connected components mismatch");
  RequireNearScalar(cc8.stats[1].cx, 1.5, 1e-6, "8-conn centroid x");
  RequireNearScalar(cc8.stats[1].cy, 1.5, 1e-6, "8-conn centroid y");
  Require(cc4.count == 3 && cc4.stats[1].area == 1 && cc4.stats[2].area == 1,
          "4-connected components mismatch");

  // BoxFilterF32 / BoxFilterF64 / GaussianBlurF32
  Image c_f32 = Image::Create(7, 7, 1, PixelType::F32, false);
  std::fill(c_f32.Data<float>(), c_f32.Data<float>() + c_f32.Pixels(), 3.25f);
  const Image b_f32 = BoxFilterF32(c_f32, 3, 3, true, BorderMode::Reflect101);
  RequireNearScalar(b_f32.At<float>(3, 3), 3.25, 1e-5, "BoxFilterF32 constant preservation");
  const Image g_f32 = GaussianBlurF32(c_f32, 5, 5, 1.2);
  RequireNearScalar(g_f32.At<float>(2, 4), 3.25, 1e-5, "GaussianBlurF32 constant preservation");
  Image c_f64 = Image::Create(5, 5, 1, PixelType::F64, false);
  std::fill(c_f64.Data<double>(), c_f64.Data<double>() + c_f64.Pixels(), 2.0);
  const Image b_f64 = BoxFilterF64(c_f64, 3, 3, false, BorderMode::Reflect101);
  RequireNearScalar(b_f64.At<double>(2, 2), 18.0, 1e-9, "BoxFilterF64 unnormalized sum");

  // Sobel3x3F32 / MagnitudeF32
  Image plane = Image::Create(7, 7, 1, PixelType::F32, false);
  for (int y = 0; y < 7; ++y)
    for (int x = 0; x < 7; ++x)
      plane.At<float>(y, x) = float(x + 2 * y);
  Image gx, gy;
  Sobel3x3F32(plane, gx, gy);
  const Image mag = MagnitudeF32(gx, gy);
  RequireNearScalar(gx.At<float>(3, 3), 8.0, 1e-5, "Sobel3x3F32 dx mismatch");
  RequireNearScalar(gy.At<float>(3, 3), 16.0, 1e-5, "Sobel3x3F32 dy mismatch");
  RequireNearScalar(mag.At<float>(3, 3), std::hypot(8.0, 16.0), 1e-5, "MagnitudeF32 mismatch");

  // DistanceTransformL2
  Image mask = Image::Create(9, 9, 1, PixelType::U8, false);
  std::fill(mask.bytes.begin(), mask.bytes.end(), uint8_t{255});
  mask.At<uint8_t>(4, 4) = 0;
  const Image dt = DistanceTransformL2(mask);
  RequireNearScalar(dt.At<float>(4, 4), 0.0, 1e-6, "DistanceTransformL2 zero pixel");
  RequireNearScalar(dt.At<float>(1, 0), std::hypot(3.0, 4.0), 1e-4, "DistanceTransformL2 (3,4,5)");
}

void TestSolversLambdaTwistP3PAndRecoverPose() {
  // 1) Wide-angle (>100 deg FOV between rays) Lambda Twist P3P recovery.
  const Eigen::Matrix3d R_gt =
      (Eigen::AngleAxisd(0.41, Eigen::Vector3d(0.2, 0.9, -0.35).normalized())).toRotationMatrix();
  const Eigen::Vector3d t_gt(1.35, -0.75, 2.10);
  const std::array<Eigen::Vector3d, 3> rays = {
      Eigen::Vector3d(-1.25, 0.18, 0.62).normalized(),
      Eigen::Vector3d(1.30, -0.27, 0.58).normalized(),
      Eigen::Vector3d(0.08, 1.38, 0.52).normalized(),
  };
  Require(std::acos(rays[0].dot(rays[1])) * 180.0 / Pi > 100.0,
          "Synthetic P3P rays must exceed 100 degrees separation");
  const std::array<double, 3> depths = {4.2, 6.7, 5.1};
  std::array<Eigen::Vector3d, 3> world_pts;
  for (int i = 0; i < 3; ++i) {
    const Eigen::Vector3d cam_pt = depths[i] * rays[i];
    world_pts[i] = R_gt.transpose() * (cam_pt - t_gt);
  }
  const std::vector<Pose> p3p_poses = SolveP3P(world_pts, rays);
  Require(!p3p_poses.empty(), "SolveP3P returned no solutions");
  double best_rot_err = 1e9, best_t_err = 1e9;
  for (const auto& pose : p3p_poses) {
    const Eigen::Matrix3d dR = pose.Rotation().toRotationMatrix() * R_gt.transpose();
    const double rot_err = std::acos(std::clamp(0.5 * (dR.trace() - 1.0), -1.0, 1.0));
    const double t_err = (pose.Translation() - t_gt).norm();
    if (rot_err + t_err < best_rot_err + best_t_err) {
      best_rot_err = rot_err;
      best_t_err = t_err;
    }
  }
  Require(best_rot_err < 1e-8 && best_t_err < 1e-8,
          "SolveP3P failed to recover ground-truth pose within 1e-8");

  // 2) Essential matrix E = [t]_x R decomposition & ray-midpoint cheirality recovery.
  const Eigen::Matrix3d R_rel =
      (Eigen::AngleAxisd(0.28, Eigen::Vector3d(-0.3, 0.85, 0.42).normalized())).toRotationMatrix();
  const Eigen::Vector3d t_rel = Eigen::Vector3d(0.8, -0.25, 0.3).normalized();
  Eigen::Matrix3d tx;
  tx << 0.0, -t_rel.z(), t_rel.y(), t_rel.z(), 0.0, -t_rel.x(), -t_rel.y(), t_rel.x(), 0.0;
  const Eigen::Matrix3d E = tx * R_rel;

  std::mt19937 rng(42);
  std::uniform_real_distribution<double> uxy(-0.9, 0.9);
  std::uniform_real_distribution<double> uz(2.5, 9.0);
  std::vector<Eigen::Vector3d> rays_a, rays_b;
  for (int i = 0; i < 24; ++i) {
    const Eigen::Vector3d P_a(uxy(rng) * 3.0, uxy(rng) * 3.0, uz(rng));
    const Eigen::Vector3d P_b = R_rel * P_a + t_rel;
    rays_a.push_back(P_a.normalized());
    rays_b.push_back(P_b.normalized());
  }
  const std::vector<uint8_t> inliers(rays_a.size(), 1);
  Pose est_rel;
  std::vector<uint8_t> cheirality;
  Require(RecoverEssentialPose(E, rays_a, rays_b, inliers, est_rel, cheirality),
          "RecoverEssentialPose failed on noise-free essential matrix");
  const Eigen::Matrix3d dR_rel = est_rel.Rotation().toRotationMatrix() * R_rel.transpose();
  const double rel_rot_err = std::acos(std::clamp(0.5 * (dR_rel.trace() - 1.0), -1.0, 1.0));
  const double rel_t_err = (est_rel.Translation().normalized() - t_rel).norm();
  Require(rel_rot_err < 1e-8 && rel_t_err < 1e-8,
          "RecoverEssentialPose rotation/translation error exceeded 1e-8");
  size_t passed_cnt = 0;
  for (uint8_t v : cheirality)
    passed_cnt += v != 0;
  Require(passed_cnt == rays_a.size(), "RecoverEssentialPose did not pass 100% cheirality");
}

void TestCorePlatformPathContainsAndSrgbToLin() {
  Require(PathContains("a/b", "a/b"), "PathContains identical path failed");
  Require(PathContains("a/b", "a/b/c/file.txt"), "PathContains child path failed");
  Require(!PathContains("a/b", "a/bc/file.txt"), "PathContains prefix trap failed");

  RequireNearScalar(SrgbToLin(-0.1f), 0.0, 1e-7, "SrgbToLin clamp low");
  RequireNearScalar(SrgbToLin(1.2f), 1.0, 1e-7, "SrgbToLin clamp high");
  RequireNearScalar(SrgbToLin(0.04045f), 0.04045 / 12.92, 1e-6, "SrgbToLin hinge value");
  RequireNearScalar(SrgbToLin(0.5f), std::pow((0.5 + 0.055) / 1.055, 2.4), 1e-6,
                    "SrgbToLin gamma branch");

  const fs::path lib = PlatformLibraryPath("rt_dir", "nvinfer_10.dll", "libnvinfer.so.10");
#ifdef _WIN32
  Require(lib.filename() == "nvinfer_10.dll", "PlatformLibraryPath Windows mismatch");
#else
  Require(lib.filename() == "libnvinfer.so.10", "PlatformLibraryPath POSIX mismatch");
#endif
}

void TestGpuDeviceBufferStreamCopyRoundtrip() {
  const Json info = GpuInfo();
  Require(info.contains("name") && !info.at("name").get<std::string>().empty(),
          "GpuInfo must report device name");
  const DeviceMemoryInfo mem = QueryDeviceMemory();
  Require(mem.total_bytes > 0 && mem.free_bytes <= mem.total_bytes,
          "QueryDeviceMemory returned invalid memory bounds");

  constexpr size_t kCount = 256;
  constexpr size_t kBytes = kCount * sizeof(uint32_t);
  HostBuffer h_in(kBytes);
  HostBuffer h_out(kBytes);
  DeviceBuffer d_a(kBytes);
  DeviceBuffer d_b(kBytes);
  auto* in_ptr = static_cast<uint32_t*>(h_in.data);
  auto* out_ptr = static_cast<uint32_t*>(h_out.data);
  for (size_t i = 0; i < kCount; ++i) {
    in_ptr[i] = uint32_t(i * 2654435761u ^ 0xA5A5A5A5u);
    out_ptr[i] = 0u;
  }

  ComputeStream stream;
  ComputeEvent done;
  MemsetDeviceAsync(d_b.data, 0, kBytes, stream.Handle());
  CopyH2DAsync(d_a.data, h_in.data, kBytes, stream.Handle());
  CopyD2DAsync(d_b.data, d_a.data, kBytes, stream.Handle());
  CopyD2HAsync(h_out.data, d_b.data, kBytes, stream.Handle());
  done.Record(stream.Handle());
  done.Synchronize();

  for (size_t i = 0; i < kCount; ++i)
    Require(out_ptr[i] == in_ptr[i], "GPU async H2D/D2D/D2H roundtrip mismatch");
}

void TestCameraMaskPureCoreImageOutput() {
  Camera cam;
  cam.label = "kb8_test";
  cam.width = 640;
  cam.height = 480;
  cam.params = {300.0, 300.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0};
  const Image mask = cam.Mask(90.0);
  Require(mask.width == 640 && mask.height == 480 && mask.channels == 1 &&
              mask.type == PixelType::U8,
          "Camera::Mask should return 640x480 U8 1-channel Image");
  Require(mask.At<uint8_t>(240, 320) == 255, "Camera::Mask center pixel must be valid (255)");
  Require(mask.At<uint8_t>(0, 0) == 0, "Camera::Mask corner pixel beyond 90 deg FOV must be 0");
}

void TestAlignmentAcceptanceDecoupledSupport() {
  const AlignmentLimits limits;  // support_fraction=0.25, median_m=0.1, p90_m=0.3
  auto has_failure = [](const Json& report, const std::string& msg) {
    for (const auto& f : report.at("failures"))
      if (f.get<std::string>() == msg)
        return true;
    return false;
  };
  auto make_tiles = [](size_t count, int64_t num_tiles) {
    std::vector<std::array<int64_t, 3>> tiles(count);
    for (size_t i = 0; i < count; ++i)
      tiles[i] = {int64_t(i % size_t(num_tiles)), 0, 0};
    return tiles;
  };

  // 1. Forest/vegetated scene: 90% close to LAS, 20% (< 25%) on valid planar surfaces across 10 tiles.
  {
    std::vector<AlignmentResidual> rows(1000);
    const auto tiles = make_tiles(1000, 10);
    for (size_t i = 0; i < 1000; ++i) {
      if (i < 200)
        rows[i] = {i, 0.03, 0.02, true};
      else if (i < 900)
        rows[i] = {i, 0.12, 0.45, false};  // close to non-planar vegetation LAS
      else
        rows[i] = {i, 0.80, 0.80, false};
    }
    const Json r = EvaluateAlignmentAcceptance(rows, tiles, limits);
    Require(r.at("passed").get<bool>(), "Vegetated scene with 90% LAS and 20% planar support should pass");
    RequireNearScalar(r.at("las_supported_fit_fraction").get<double>(), 0.9, 1e-12,
                      "las_supported_fit_fraction");
    RequireNearScalar(r.at("supported_fit_fraction").get<double>(), 0.2, 1e-12,
                      "supported_fit_fraction");
    Require(r.at("las_supported_fit_points").get<size_t>() == 900, "las_supported_fit_points");
    Require(r.at("supported_fit_points").get<size_t>() == 200, "supported_fit_points");
    Require(r.at("las_supported_fit_tiles").get<size_t>() == 10, "las_supported_fit_tiles");
    Require(r.at("supported_fit_tiles").get<size_t>() == 10, "supported_fit_tiles");
  }

  // 2. Misaligned scene: only 20% close to LAS (even if all 200 are planar).
  {
    std::vector<AlignmentResidual> rows(1000);
    const auto tiles = make_tiles(1000, 10);
    for (size_t i = 0; i < 1000; ++i)
      rows[i] = i < 200 ? AlignmentResidual{i, 0.03, 0.02, true}
                        : AlignmentResidual{i, 0.60, 0.60, false};
    const Json r = EvaluateAlignmentAcceptance(rows, tiles, limits);
    Require(!r.at("passed").get<bool>(), "Misaligned scene with 20% LAS support must fail");
    Require(has_failure(r, "LAS support fraction below minimum"),
            "Expected LAS support fraction below minimum failure");
  }

  // 3a. Under-constrained planar count: 90% close to LAS, only 80 (< 100) planar points.
  {
    std::vector<AlignmentResidual> rows(1000);
    const auto tiles = make_tiles(1000, 10);
    for (size_t i = 0; i < 1000; ++i) {
      if (i < 80)
        rows[i] = {i, 0.03, 0.02, true};
      else if (i < 900)
        rows[i] = {i, 0.10, 0.10, false};
      else
        rows[i] = {i, 0.80, 0.80, false};
    }
    const Json r = EvaluateAlignmentAcceptance(rows, tiles, limits);
    Require(!r.at("passed").get<bool>(), "Scene with < 100 planar points must fail");
    Require(has_failure(r, "Insufficient stable surface support or spatial coverage"),
            "Expected insufficient planar support failure");
  }

  // 3b. Under-constrained planar spatial coverage: 150 planar points confined to 3 (< 5) tiles.
  {
    std::vector<AlignmentResidual> rows(1000);
    const auto tiles = make_tiles(1000, 10);
    for (size_t i = 0; i < 1000; ++i) {
      const bool planar_tile = (i % 10) < 3;
      if (planar_tile && i < 500)
        rows[i] = {i, 0.03, 0.02, true};
      else if (i < 900)
        rows[i] = {i, 0.10, 0.10, false};
      else
        rows[i] = {i, 0.80, 0.80, false};
    }
    const Json r = EvaluateAlignmentAcceptance(rows, tiles, limits);
    Require(!r.at("passed").get<bool>(), "Scene with planar points in < 5 tiles must fail");
    Require(has_failure(r, "Insufficient stable surface support or spatial coverage"),
            "Expected insufficient spatial coverage failure");
  }

  // 4a. Excessive median plane error (> 0.10 m).
  {
    std::vector<AlignmentResidual> rows(1000);
    const auto tiles = make_tiles(1000, 10);
    for (size_t i = 0; i < 1000; ++i)
      rows[i] = i < 400 ? AlignmentResidual{i, 0.15, 0.12, true}
                        : AlignmentResidual{i, 0.15, 0.15, false};
    const Json r = EvaluateAlignmentAcceptance(rows, tiles, limits);
    Require(!r.at("passed").get<bool>(), "Scene with median plane error > 0.10 m must fail");
    Require(has_failure(r, "Supported plane error exceeds delivery limits"),
            "Expected plane median delivery limit failure");
  }

  // 4b. Excessive P90 plane error (> 0.30 m).
  {
    std::vector<AlignmentResidual> rows(1000);
    const auto tiles = make_tiles(1000, 10);
    for (size_t i = 0; i < 1000; ++i) {
      if (i < 300)
        rows[i] = {i, 0.05, 0.02, true};
      else if (i < 400)
        rows[i] = {i, 0.25, 0.35, true};
      else
        rows[i] = {i, 0.15, 0.15, false};
    }
    const Json r = EvaluateAlignmentAcceptance(rows, tiles, limits);
    Require(!r.at("passed").get<bool>(), "Scene with P90 plane error > 0.30 m must fail");
    Require(has_failure(r, "Supported plane error exceeds delivery limits"),
            "Expected plane P90 delivery limit failure");
  }

  // 4c. Regional tile (>= 30 planar points) P90 > 0.50 m even when global median/P90 pass.
  {
    std::vector<AlignmentResidual> rows(1000);
    const auto tiles = make_tiles(1000, 10);
    for (size_t i = 0; i < 1000; ++i) {
      if (i < 900) {
        const double plane = (i % 10 == 0 && i < 350) ? 0.60 : 0.02;
        rows[i] = {i, 0.05, plane, true};
      } else {
        rows[i] = {i, 0.10, 0.10, false};
      }
    }
    const Json r = EvaluateAlignmentAcceptance(rows, tiles, limits);
    Require(!r.at("passed").get<bool>(), "Scene with regional tile P90 > 0.50 m must fail");
    Require(has_failure(r, "Regional plane P90 exceeds limit"),
            "Expected regional plane P90 failure");
  }
}

void WriteTestExifJpeg(const fs::path& path, double relative_ev) {
  const double t_i = 0.01 * std::exp2(std::clamp(relative_ev, -12.0, 12.0));
  uint32_t num = 1, den = 100;
  if (t_i >= 0.01) {
    den = 1000000;
    num = static_cast<uint32_t>(std::clamp<long long>(std::llround(t_i * 1000000.0), 1LL, 4000000000LL));
  } else {
    num = 1000;
    den = static_cast<uint32_t>(std::clamp<long long>(std::llround(1000.0 / t_i), 1LL, 4000000000LL));
  }
  std::vector<uint8_t> app1(102, 0);
  std::memcpy(app1.data(), "Exif\0\0", 6);
  uint8_t* t = app1.data() + 6;
  t[0] = 'I';
  t[1] = 'I';
  auto put_u16 = [&](size_t off, uint16_t v) {
    t[off] = uint8_t(v & 0xffu);
    t[off + 1] = uint8_t((v >> 8) & 0xffu);
  };
  auto put_u32 = [&](size_t off, uint32_t v) {
    t[off] = uint8_t(v & 0xffu);
    t[off + 1] = uint8_t((v >> 8) & 0xffu);
    t[off + 2] = uint8_t((v >> 16) & 0xffu);
    t[off + 3] = uint8_t((v >> 24) & 0xffu);
  };
  auto put_entry = [&](size_t off, uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
    put_u16(off, tag);
    put_u16(off + 2, type);
    put_u32(off + 4, count);
    put_u32(off + 8, value);
  };
  put_u16(2, 42);
  put_u32(4, 8);
  put_u16(8, 2);
  put_entry(10, 0x0112, 3, 1, 1);
  put_entry(22, 0x8769, 4, 1, 38);
  put_u32(34, 0);
  put_u16(38, 3);
  put_entry(40, 0x829A, 5, 1, 80);
  put_entry(52, 0x829D, 5, 1, 88);
  put_entry(64, 0x8827, 3, 1, 100);
  put_u32(76, 0);
  put_u32(80, num);
  put_u32(84, den);
  put_u32(88, 1);
  put_u32(92, 1);

  std::ofstream out(path, std::ios::binary);
  Require(bool(out), "Failed to write test EXIF JPEG");
  const uint16_t seg_len = static_cast<uint16_t>(app1.size() + 2);
  const uint8_t soi_app1[4] = {0xFF, 0xD8, 0xFF, 0xE1};
  const uint8_t len_be[2] = {uint8_t((seg_len >> 8) & 0xffu), uint8_t(seg_len & 0xffu)};
  const uint8_t eoi[2] = {0xFF, 0xD9};
  out.write(reinterpret_cast<const char*>(soi_app1), 4);
  out.write(reinterpret_cast<const char*>(len_be), 2);
  out.write(reinterpret_cast<const char*>(app1.data()), static_cast<std::streamsize>(app1.size()));
  out.write(reinterpret_cast<const char*>(eoi), 2);
}

void TestExportNormalizedJpegStripsExif() {
  TempDirGuard tmp("norm_jpeg_exif_strip");
  const fs::path raw_jpg = tmp.path / "raw.jpg";
  const fs::path exif_stub = tmp.path / "stub.jpg";
  const fs::path src_jpg = tmp.path / "src_with_exif.jpg";
  const fs::path dst_jpg = tmp.path / "dst_normalized.jpg";

  Image img = Image::Create(16, 16, 3, PixelType::U8, false);
  for (int y = 0; y < img.height; ++y)
    for (int x = 0; x < img.width; ++x) {
      img.At<uint8_t>(y, x, 0) = uint8_t(64 + x * 4);
      img.At<uint8_t>(y, x, 1) = uint8_t(80 + y * 4);
      img.At<uint8_t>(y, x, 2) = 128;
    }
  WriteImage(raw_jpg, img);
  WriteTestExifJpeg(exif_stub, 0.5);

  auto read_bytes = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Failed to read temp JPEG");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  const auto raw_bytes = read_bytes(raw_jpg);
  const auto stub_bytes = read_bytes(exif_stub);
  Require(raw_bytes.size() > 2 && raw_bytes[0] == 0xFF && raw_bytes[1] == 0xD8,
          "Invalid raw JPEG SOI");
  Require(stub_bytes.size() > 4 && stub_bytes[2] == 0xFF && stub_bytes[3] == 0xE1,
          "Invalid EXIF stub APP1");

  // Splice valid EXIF APP1 segment (from stub without trailing EOI) right after raw SOI.
  {
    std::ofstream out(src_jpg, std::ios::binary);
    Require(bool(out), "Failed to write EXIF-injected JPEG");
    out.write(reinterpret_cast<const char*>(raw_bytes.data()), 2);
    out.write(reinterpret_cast<const char*>(stub_bytes.data() + 2),
              static_cast<std::streamsize>(stub_bytes.size() - 4));
    out.write(reinterpret_cast<const char*>(raw_bytes.data() + 2),
              static_cast<std::streamsize>(raw_bytes.size() - 2));
  }
  Require(ReadJpegExifEv(src_jpg).has_value(),
          "Source JPEG for normalization test should carry EXIF exposure");

  PhotometricCorrection corr;
  corr.source_camera.width = 16;
  corr.source_camera.height = 16;
  corr.source_camera.params = {10.0, 10.0, 8.0, 8.0, 0.0, 0.0, 0.0, 0.0};
  corr.wb_gains = {1.0, 1.0, 1.0};
  corr.pixel_ev_shift = 0.1;
  ExportNormalizedJpeg(src_jpg, dst_jpg, std::nullopt, corr, 97, nullptr);

  const Json hdr = ImageHeader(dst_jpg);
  Require(hdr.at("width").get<int>() == 16 && hdr.at("height").get<int>() == 16 &&
              hdr.at("orientation").get<int>() == 1,
          "Normalized JPEG geometry/orientation mismatch");
  Require(!ReadJpegExifEv(dst_jpg).has_value(),
          "ExportNormalizedJpeg must strip EXIF exposure tags");
}

void TestExportNormalizedJpegHighlightSafeWb() {
  TempDirGuard tmp("norm_jpeg_highlight_wb");
  const fs::path src_jpg = tmp.path / "src.jpg";
  const fs::path dst_lut = tmp.path / "dst_lut.jpg";
  const fs::path dst_map = tmp.path / "dst_map.jpg";

  // 128x64 test chart:
  //   - Left-top quadrant [0..31, 0..31]: clipped pure white (255, 255, 255)
  //   - Mid-top quadrant  [0..31, 32..63]: midtone gray (140, 140, 140)
  //   - Right-top band    [0..31, 64..127]: bright blue sky (140, 190, 255)
  //   - Bottom half       [32..63, 0..127]: 64-step neutral highlight ramp (192..255, 2 px per step)
  Image src = Image::Create(128, 64, 3, PixelType::U8, false);
  for (int y = 0; y < 32; ++y) {
    for (int x = 0; x < 32; ++x) {
      src.At<uint8_t>(y, x, 0) = 255;
      src.At<uint8_t>(y, x, 1) = 255;
      src.At<uint8_t>(y, x, 2) = 255;
    }
    for (int x = 32; x < 64; ++x) {
      src.At<uint8_t>(y, x, 0) = 140;
      src.At<uint8_t>(y, x, 1) = 140;
      src.At<uint8_t>(y, x, 2) = 140;
    }
    for (int x = 64; x < 128; ++x) {
      // WriteImage expects BGR order: blue sky R=140, G=190, B=255 -> (B=255, G=190, R=140).
      src.At<uint8_t>(y, x, 0) = 255;
      src.At<uint8_t>(y, x, 1) = 190;
      src.At<uint8_t>(y, x, 2) = 140;
    }
  }
  for (int y = 32; y < 64; ++y) {
    for (int x = 0; x < 128; ++x) {
      const uint8_t v = uint8_t(192 + (x / 2));
      src.At<uint8_t>(y, x, 0) = v;
      src.At<uint8_t>(y, x, 1) = v;
      src.At<uint8_t>(y, x, 2) = v;
    }
  }
  WriteImage(src_jpg, src);

  PhotometricCorrection corr;
  corr.source_camera.width = 128;
  corr.source_camera.height = 64;
  corr.source_camera.params = {80.0, 80.0, 64.0, 32.0, 0.0, 0.0, 0.0, 0.0};
  corr.wb_gains = {1.224, 0.949, 0.849};
  corr.pixel_ev_shift = 0.0;

  const CropWindow win{0, 0, 128, 64};
  const VignettingLut lut = BuildVignettingLut(corr.source_camera, corr.vig_coeffs_rgb);
  const VignettingMap map =
      BuildVignettingMap(corr.source_camera, corr.vig_coeffs_rgb, win, &lut);
  ExportNormalizedJpeg(src_jpg, dst_lut, win, corr, 99, &lut, nullptr);
  ExportNormalizedJpeg(src_jpg, dst_map, win, corr, 99, &lut, &map);

  auto read_all = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read highlight WB output JPEG");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  Require(read_all(dst_lut) == read_all(dst_map),
          "Highlight-safe WB LUT and precomputed VignettingMap paths must be bit-identical");

  const Image out = ReadImage(dst_lut, ImageReadMode::ColorRgb);
  Require(out.width == 128 && out.height == 64 && out.channels == 3,
          "Highlight WB output shape mismatch");

  // 1. Clipped pure white center (16, 16) must remain neutral bright white (no B=237 yellow cast).
  const int wr = out.At<uint8_t>(16, 16, 0);
  const int wg = out.At<uint8_t>(16, 16, 1);
  const int wb = out.At<uint8_t>(16, 16, 2);
  Require(wr >= 250 && wg >= 250 && wb >= 250,
          "Clipped pure white must stay >= 250 across RGB, got (" + std::to_string(wr) + "," +
              std::to_string(wg) + "," + std::to_string(wb) + ")");
  Require(std::abs(wr - wb) <= 2 && std::abs(wr - wg) <= 2,
          "Clipped pure white must remain neutral without WB color cast, got (" +
              std::to_string(wr) + "," + std::to_string(wg) + "," + std::to_string(wb) + ")");

  // 2. Midtone gray center (16, 48) must still receive full WB correction (R > G > B).
  const int gr = out.At<uint8_t>(16, 48, 0);
  const int gg = out.At<uint8_t>(16, 48, 1);
  const int gb = out.At<uint8_t>(16, 48, 2);
  Require(gr >= gg + 12 && gg >= gb + 4,
          "Midtone gray must retain full WB shift, got (" + std::to_string(gr) + "," +
              std::to_string(gg) + "," + std::to_string(gb) + ")");

  // 3. Bright blue sky (16, 96) is single-channel saturated only (min_lin << 0.88), so WB stays intact.
  const int sr = out.At<uint8_t>(16, 96, 0);
  const int sb = out.At<uint8_t>(16, 96, 2);
  Require(sr >= 148 && sb <= 242,
          "Colored single-channel highlight (blue sky) must preserve WB gains, got R=" +
              std::to_string(sr) + " B=" + std::to_string(sb));

  // 4. Neutral ramp (y=48, x=0..126) must remain monotonic without highlight inversion (<=2 LSB JPEG tol).
  for (int c = 0; c < 3; ++c) {
    int running_max = 0;
    for (int step = 0; step < 64; ++step) {
      const int v = out.At<uint8_t>(48, step * 2 + 1, c);
      Require(v + 2 >= running_max,
              "Neutral highlight ramp inverted on channel " + std::to_string(c) + " at step " +
                  std::to_string(step) + " (val=" + std::to_string(v) +
                  ", prev_max=" + std::to_string(running_max) + ")");
      running_max = std::max(running_max, v);
    }
  }

  // 5. Darkened exposure shift (pixel_ev_shift=+0.5) + non-zero 3-channel vignetting:
  //    a) LUT vs precomputed VignettingMap remain bit-identical across non-trivial vignetting;
  //    b) Clipped white stays neutral;
  //    c) Neutral highlight ramp stays strictly monotonic on R (catches wb_sat=1.0 regression,
  //       which would cause a ~10-LSB R inversion when wb_r=1.224 > 1.0 under darkening).
  {
    PhotometricCorrection dark_corr = corr;
    dark_corr.pixel_ev_shift = 0.5;
    dark_corr.vig_coeffs_rgb = {{{-0.24, 0.06, -0.01}, {-0.20, 0.05, -0.01}, {-0.28, 0.08, -0.02}}};
    const VignettingLut dark_lut =
        BuildVignettingLut(dark_corr.source_camera, dark_corr.vig_coeffs_rgb);
    const VignettingMap dark_map =
        BuildVignettingMap(dark_corr.source_camera, dark_corr.vig_coeffs_rgb, win, &dark_lut);
    const fs::path dark_lut_jpg = tmp.path / "dark_lut.jpg";
    const fs::path dark_map_jpg = tmp.path / "dark_map.jpg";
    ExportNormalizedJpeg(src_jpg, dark_lut_jpg, win, dark_corr, 99, &dark_lut, nullptr);
    ExportNormalizedJpeg(src_jpg, dark_map_jpg, win, dark_corr, 99, &dark_lut, &dark_map);
    Require(read_all(dark_lut_jpg) == read_all(dark_map_jpg),
            "Highlight-safe WB LUT and VignettingMap must be bit-identical under non-zero vignetting");

    // Check monotonicity & clipped-white neutrality with zero vignetting under darkening.
    PhotometricCorrection dark_novig = corr;
    dark_novig.pixel_ev_shift = 0.5;
    const fs::path dark_novig_jpg = tmp.path / "dark_novig.jpg";
    ExportNormalizedJpeg(src_jpg, dark_novig_jpg, win, dark_novig, 99, nullptr, nullptr);
    const Image dout = ReadImage(dark_novig_jpg, ImageReadMode::ColorRgb);
    const int dwr = dout.At<uint8_t>(16, 16, 0);
    const int dwg = dout.At<uint8_t>(16, 16, 1);
    const int dwb = dout.At<uint8_t>(16, 16, 2);
    Require(std::abs(dwr - dwb) <= 2 && std::abs(dwr - dwg) <= 2,
            "Darkened clipped white must remain neutral, got (" + std::to_string(dwr) + "," +
                std::to_string(dwg) + "," + std::to_string(dwb) + ")");
    for (int c = 0; c < 3; ++c) {
      int running_max = 0;
      for (int step = 0; step < 64; ++step) {
        const int v = dout.At<uint8_t>(48, step * 2 + 1, c);
        Require(v + 2 >= running_max,
                "Darkened neutral highlight ramp inverted on channel " + std::to_string(c) +
                    " at step " + std::to_string(step) + " (val=" + std::to_string(v) +
                    ", prev_max=" + std::to_string(running_max) + ")");
        running_max = std::max(running_max, v);
      }
    }
  }

  // 6. Non-finite or negative WB/exposure gains must fail loudly instead of producing NaN LUT reads.
  {
    PhotometricCorrection bad_corr = corr;
    bad_corr.wb_gains = {std::numeric_limits<double>::infinity(), 1.0, 1.0};
    bool threw = false;
    try {
      ExportNormalizedJpeg(src_jpg, tmp.path / "bad.jpg", win, bad_corr, 97, nullptr, nullptr);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "ExportNormalizedJpeg must reject non-finite wb_gains");
  }
}

struct PhotometricFixture {
  Scene scene;
  Reconstruction model;
  std::vector<uint32_t> written;
  std::vector<Eigen::Matrix3d> rotations;
  std::vector<Eigen::Vector3d> translations;
  std::vector<Eigen::Vector3d> centers;
  std::vector<double> seconds;
  std::array<PhotometricCamGrid, 2> grids;
  std::vector<PhotometricViewData> views;
};

PhotometricFixture BuildPhotometricFixture(int n_frames, const std::vector<double>& ev_l,
                                           const std::vector<double>& ev_r,
                                           const std::vector<double>& frame_times,
                                           int outlier_img = -1, double outlier_ev_bias = 0.0) {
  PhotometricFixture fx;
  const Camera cam0 = MakeFisheyeCamera(0);
  const Camera cam1 = MakeFisheyeCamera(1);
  fx.model.cameras = {cam0, cam1};
  fx.scene.cameras = {cam0, cam1};

  constexpr int kGrid = 64;
  const double scale = double(kGrid) / double(cam0.width);
  for (int c = 0; c < 2; ++c) {
    auto& g = fx.grids[size_t(c)];
    g.width = kGrid;
    g.height = kGrid;
    g.scale_x = scale;
    g.scale_y = scale;
    g.grid_cam = fx.model.cameras[size_t(c)];
    g.rays.resize(size_t(kGrid) * size_t(kGrid));
    g.rho.resize(size_t(kGrid) * size_t(kGrid));
    g.domain = Image::Create(kGrid, kGrid, 1, PixelType::U8, false);
    std::memset(g.domain.bytes.data(), 255, g.domain.bytes.size());
    for (int y = 0; y < kGrid; ++y) {
      for (int x = 0; x < kGrid; ++x) {
        const size_t idx = size_t(y) * size_t(kGrid) + size_t(x);
        const double px = (x + 0.5) / scale;
        const double py = (y + 0.5) / scale;
        const auto& cam = fx.model.cameras[size_t(c)];
        const double dx = (px - cam.params[2]) / cam.params[0];
        const double dy = (py - cam.params[3]) / cam.params[1];
        const double r = std::hypot(dx, dy);
        if (r >= cam.Radius(160.0)) {
          g.rays[idx] = Eigen::Vector3d::UnitZ();
          g.rho[idx] = 2.0f;
          g.domain.bytes[idx] = 0;
          continue;
        }
        const Eigen::Vector3d ray = cam.Ray({px, py}).normalized();
        g.rays[idx] = ray;
        const double theta = std::acos(std::clamp(ray.z(), -1.0, 1.0));
        g.rho[idx] = float(theta / (80.0 * Pi / 180.0));
      }
    }
  }

  const uint32_t n_imgs = uint32_t(n_frames * 2);
  fx.model.images.resize(n_imgs);
  fx.scene.images.resize(n_imgs);
  fx.written.resize(n_imgs);
  fx.rotations.resize(n_imgs, Eigen::Matrix3d::Identity());
  fx.translations.resize(n_imgs);
  fx.centers.resize(n_imgs);
  fx.seconds.resize(n_imgs);
  fx.views.resize(n_imgs);

  for (int f = 0; f < n_frames; ++f) {
    const double t = frame_times[size_t(f)];
    const Eigen::Vector3d center_l(0.0, 0.0, double(f) * 1.2);
    const Eigen::Vector3d center_r(0.1, 0.0, double(f) * 1.2);
    for (int side = 0; side < 2; ++side) {
      const uint32_t id = uint32_t(2 * f + side);
      const Eigen::Vector3d cpos = (side == 0) ? center_l : center_r;
      fx.written[id] = id;
      fx.model.images[id].camera = uint32_t(side);
      fx.model.images[id].registered = true;
      fx.model.images[id].pose.Set(Eigen::Quaterniond::Identity(), -cpos);
      fx.scene.images[id].id = id;
      fx.scene.images[id].camera = uint32_t(side);
      fx.scene.images[id].seconds = t;
      fx.centers[id] = cpos;
      fx.translations[id] = -cpos;
      fx.seconds[id] = t;

      const double ev = (side == 0) ? ev_l[size_t(f)] : ev_r[size_t(f)];
      const bool is_outlier = (int(id) == outlier_img);
      auto& v = fx.views[id];
      v.rgb_lin = Image::Create(kGrid, kGrid, 3, PixelType::F32, false);
      v.lum_srgb = Image::Create(kGrid, kGrid, 1, PixelType::F32, false);
      v.max_srgb = Image::Create(kGrid, kGrid, 1, PixelType::F32, false);
      v.grad_srgb = Image::Create(kGrid, kGrid, 1, PixelType::F32, true);
      v.depth = Image::Create(kGrid, kGrid, 1, PixelType::F32, true);
      v.depth_smooth = Image::Create(kGrid, kGrid, 1, PixelType::U8, true);
      v.static_mask = Image::Create(kGrid, kGrid, 1, PixelType::U8, false);
      std::memset(v.static_mask.bytes.data(), 255, v.static_mask.bytes.size());
      for (int y = 0; y < kGrid; ++y) {
        float* rp = v.rgb_lin.Row<float>(y);
        float* lp = v.lum_srgb.Row<float>(y);
        float* mp = v.max_srgb.Row<float>(y);
        for (int x = 0; x < kGrid; ++x) {
          const double px_ev =
              is_outlier ? (y < kGrid / 2 ? ev + outlier_ev_bias : ev - outlier_ev_bias) : ev;
          const float val = float(0.10 * std::exp2(px_ev));
          rp[3 * x + 0] = val;
          rp[3 * x + 1] = val;
          rp[3 * x + 2] = val;
          const float sr = std::clamp(std::pow(val, 1.0f / 2.2f), 0.0f, 1.0f);
          lp[x] = sr;
          mp[x] = sr;
        }
      }
    }
  }

  // Create dense static SfM 3D points along the corridor visible from consecutive L/R frames.
  std::mt19937 rng(123);
  std::uniform_real_distribution<double> u_lat(-1.6, 1.6);
  for (int f = 0; f < n_frames; ++f) {
    for (int k = 0; k < 6; ++k) {
      ModelPoint pt;
      const double xw = (k % 2 == 0 ? -1.2 : 1.2) + 0.3 * u_lat(rng);
      const double yw = u_lat(rng);
      const double zw = double(f) * 1.2 + 4.5 + 0.3 * double(k);
      pt.xyz = {xw, yw, zw};
      pt.error = 0.25;
      for (uint32_t id = 0; id < n_imgs; ++id) {
        const Eigen::Vector3d p_cam = pt.xyz - fx.centers[id];
        if (p_cam.z() <= 1.2 || p_cam.z() >= 11.0)
          continue;
        const auto& cam = fx.model.cameras[fx.model.images[id].camera];
        const Eigen::Vector2d px = cam.Project(p_cam);
        const double u = px.x() * scale - 0.5;
        const double v = px.y() * scale - 0.5;
        if (u < 2.0 || u >= kGrid - 3.0 || v < 2.0 || v >= kGrid - 3.0)
          continue;
        if (int(id) == outlier_img && std::abs(v - (kGrid * 0.5 - 0.5)) < 2.0)
          continue;
        const uint32_t fid = uint32_t(fx.model.images[id].pixels.size());
        fx.model.images[id].pixels.push_back(px);
        fx.model.images[id].points.push_back(fx.model.points.size());
        pt.track.push_back({id, fid});
      }
      if (pt.track.size() >= 3)
        fx.model.points.push_back(std::move(pt));
      else
        for (const auto& o : pt.track)
          fx.model.images[o.image].pixels.pop_back(), fx.model.images[o.image].points.pop_back();
    }
  }
  if (outlier_img >= 0 && uint32_t(outlier_img) < n_imgs) {
    std::vector<size_t> hi_pts, lo_pts;
    for (size_t pi = 0; pi < fx.model.points.size(); ++pi) {
      const auto& pt = fx.model.points[pi];
      if (pt.track.size() < 4)
        continue;
      for (const auto& o : pt.track) {
        if (int(o.image) != outlier_img)
          continue;
        const double v = fx.model.images[o.image].pixels[o.feature].y() * scale - 0.5;
        if (v < kGrid * 0.5 - 0.5)
          hi_pts.push_back(pi);
        else
          lo_pts.push_back(pi);
        break;
      }
    }
    const size_t keep = std::min(hi_pts.size(), lo_pts.size());
    auto drop_excess = [&](const std::vector<size_t>& pts) {
      for (size_t i = keep; i < pts.size(); ++i) {
        auto& tr = fx.model.points[pts[i]].track;
        tr.erase(std::remove_if(tr.begin(), tr.end(),
                                [&](const auto& e) {
                                  return int(e.image) == outlier_img;
                                }),
                 tr.end());
      }
    };
    drop_excess(hi_pts);
    drop_excess(lo_pts);
  }
  return fx;
}

void TestPhotometricCalibrationUntiedAndPerLensExif() {
  // 1. Untied post-trim frame should bridge smoothly from same-lens neighbors instead of spiking to -med.
  {
    constexpr int n_frames = 20;
    std::vector<double> ev_l(n_frames), ev_r(n_frames), times(n_frames);
    for (int f = 0; f < n_frames; ++f) {
      const double ev = -1.2 + 2.0 * (double(f) / double(n_frames - 1));
      ev_l[size_t(f)] = ev;
      ev_r[size_t(f)] = ev;
      times[size_t(f)] = (f < 10) ? double(f) * 0.5 : (f == 10 ? 9.0 : 13.0 + double(f - 11) * 0.5);
    }
    constexpr int outlier_id = 20;  // frame 10, lens L (isolated by >2.5s time gap + 2.5 EV outlier)
    auto fx = BuildPhotometricFixture(n_frames, ev_l, ev_r, times, outlier_id, 2.5);
    const PhotometricCalibration cal = SolvePhotometricCalibration(
        fx.scene, fx.model, nullptr, fx.written, fx.rotations, fx.translations, fx.centers,
        fx.seconds, fx.grids, fx.views, 2);
    Require(cal.calibrated, "Untied-frame fixture failed photometric calibration");
    Require(cal.exposure_valid[outlier_id] == 1, "Bridged untied frame should remain valid");
    const double neighbor_avg =
        0.5 * (cal.exposure_ev[outlier_id - 2] + cal.exposure_ev[outlier_id + 2]);
    RequireNearScalar(cal.exposure_ev[outlier_id], neighbor_avg, 0.15,
                      "Untied post-trim frame spiked instead of bridging from same-lens neighbors");
  }

  // 2. Per-lens EXIF verification: L matches EXIF (alpha=0.8), R copies L's EXIF while staying flat.
  {
    constexpr int n_frames = 24;
    std::vector<double> ev_l(n_frames), ev_r(n_frames), times(n_frames);
    for (int f = 0; f < n_frames; ++f) {
      ev_l[size_t(f)] = -1.5 + 3.0 * (double(f) / double(n_frames - 1));
      ev_r[size_t(f)] = 0.08 * std::sin(0.4 * double(f));
      times[size_t(f)] = double(f) * 0.5;
    }
    auto fx = BuildPhotometricFixture(n_frames, ev_l, ev_r, times);
    const fs::path tmp_dir = fs::temp_directory_path() / "geosun_photometric_exif_test";
    fs::create_directories(tmp_dir);
    for (int f = 0; f < n_frames; ++f) {
      const double exif_ev = ev_l[size_t(f)] / 0.8;
      for (int side = 0; side < 2; ++side) {
        const uint32_t id = uint32_t(2 * f + side);
        const fs::path jpg = tmp_dir / ("img_" + std::to_string(id) + ".jpg");
        WriteTestExifJpeg(jpg, exif_ev);
        fx.scene.images[id].source = jpg;
      }
    }
    const PhotometricCalibration cal = SolvePhotometricCalibration(
        fx.scene, fx.model, nullptr, fx.written, fx.rotations, fx.translations, fx.centers,
        fx.seconds, fx.grids, fx.views, 2);
    RemoveAll(tmp_dir);
    Require(cal.calibrated, "Per-lens EXIF fixture failed photometric calibration");
    const auto& exif_rep = cal.report.at("exif_prior");
    Require(exif_rep.at("per_camera_active").at(0).get<bool>(),
            "Primary lens L should activate EXIF prior");
    Require(!exif_rep.at("per_camera_active").at(1).get<bool>(),
            "Secondary lens R with copied wrong EXIF must reject EXIF prior");
    std::vector<double> diffs;
    for (int f = 0; f < n_frames; ++f) {
      diffs.push_back(cal.exposure_ev[size_t(2 * f)] - ev_l[size_t(f)]);
      diffs.push_back(cal.exposure_ev[size_t(2 * f + 1)] - ev_r[size_t(f)]);
    }
    std::sort(diffs.begin(), diffs.end());
    const double med_diff = diffs[diffs.size() / 2];
    for (double d : diffs) {
      RequireNearScalar(d, med_diff, 0.15,
                        "Per-lens EXIF calibration drifted from ground-truth relative exposure");
    }
  }

  // 3. No-EXIF corridor with constant exposure stays bounded without drifting.
  {
    constexpr int n_frames = 30;
    std::vector<double> ev_l(n_frames, 0.0), ev_r(n_frames, 0.0), times(n_frames);
    for (int f = 0; f < n_frames; ++f)
      times[size_t(f)] = double(f) * 0.5;
    auto fx = BuildPhotometricFixture(n_frames, ev_l, ev_r, times);
    const PhotometricCalibration cal = SolvePhotometricCalibration(
        fx.scene, fx.model, nullptr, fx.written, fx.rotations, fx.translations, fx.centers,
        fx.seconds, fx.grids, fx.views, 2);
    Require(cal.calibrated, "No-EXIF corridor fixture failed photometric calibration");
    for (size_t id = 0; id < fx.written.size(); ++id) {
      RequireNearScalar(cal.exposure_ev[id], 0.0, 0.15,
                        "No-EXIF constant corridor drifted unexpectedly");
    }
  }
}

void TestMonocularLasNormalFusionAndDepthAlignment() {
  auto encode_oct = [](Eigen::Vector3f n) -> uint32_t {
    n.normalize();
    const float s = std::abs(n.x()) + std::abs(n.y()) + std::abs(n.z());
    float x = n.x() / s, y = n.y() / s;
    if (n.z() < 0.f) {
      const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
      const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
      x = fx;
      y = fy;
    }
    const uint32_t u = uint32_t(std::lround((x * 0.5f + 0.5f) * 65534.f)) + 1u;
    const uint32_t v = uint32_t(std::lround((y * 0.5f + 0.5f) * 65534.f)) + 1u;
    return (u << 16) | v;
  };
  auto make_est = [](int size, float log_scale,
                     const std::function<void(int, int, float&, Eigen::Vector3f&, float&, float&)>& fill) {
    MonocularEstimate est;
    est.normal = Image::Create(size, size, 3, PixelType::F32, false);
    est.logd = Image::Create(size, size, 1, PixelType::F32, false);
    est.sky = Image::Create(size, size, 1, PixelType::F32, false);
    est.see_through = Image::Create(size, size, 1, PixelType::F32, true);
    est.valid = Image::Create(size, size, 1, PixelType::F32, false);
    est.log_scale = log_scale;
    est.transform = {size, 0, 0, size, size, false};
    for (int y = 0; y < size; ++y)
      for (int x = 0; x < size; ++x) {
        float ld = 0.f, sky = 0.f, val = 1.f;
        Eigen::Vector3f n(0.f, 0.f, -1.f);
        fill(x, y, ld, n, sky, val);
        est.logd.At<float>(y, x) = ld;
        est.sky.At<float>(y, x) = sky;
        est.valid.At<float>(y, x) = val;
        float* np = &est.normal.At<float>(y, x, 0);
        np[0] = n.x();
        np[1] = n.y();
        np[2] = n.z();
      }
    return est;
  };

  Camera grid;
  grid.label = "R";
  grid.width = 96;
  grid.height = 96;
  grid.params = {120.0, 120.0, 48.0, 48.0, 0.0, 0.0, 0.0, 0.0};
  const MonocularLens lens = PlanMonocularLens(grid, grid, 64);
  Require(lens.input_size == 64 && lens.covered_pixels == 96u * 96u,
          "Single-pass lens plan must record input_size and covered_pixels");

  Image allowed = Image::Create(96, 96, 1, PixelType::U8, false);
  std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

  // 1) Normal fusion with ns.x == 0: previously collapsed to 0% fused or flipped 180 degrees.
  {
    const Eigen::Vector3f nm = Eigen::Vector3f(0.0f, 0.35f, -std::sqrt(1.0f - 0.35f * 0.35f));
    const MonocularEstimate est = make_est(64, std::log(2.0f),
        [&](int, int, float& ld, Eigen::Vector3f& n, float& sky, float& val) {
          ld = 0.0f;
          n = nm;
          sky = 0.0f;
          val = 1.0f;
        });
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    const uint32_t las_code = encode_oct({0.0f, 0.0f, -1.0f});
    std::vector<uint32_t> las_codes(96 * 96, las_code);
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x)
        las_depth.At<float>(y, x) = 2.0f;

    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes);
    const auto& nf = res.report.at("las_normal_fusion");
    Require(nf.at("fused_pixels").get<size_t>() > 6000,
            "FuseLasNormals should fuse majority of planar ns.x == 0 pixels");
    Require(nf.at("median_angle_after_deg").get<double>() <
                nf.at("median_angle_before_deg").get<double>(),
            "FuseLasNormals should reduce median normal angle error");
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x) {
        const uint8_t* rgb = &res.normal_rgb.At<uint8_t>(y, x, 0);
        const Eigen::Vector3d n(double(rgb[2]) / 127.5 - 1.0, double(rgb[1]) / 127.5 - 1.0,
                                double(rgb[0]) / 127.5 - 1.0);
        const float* rp = &lens.rays.At<float>(y, x, 0);
        const Eigen::Vector3d r(rp[0], rp[1], rp[2]);
        Require(n.dot(r) <= 0.02, "Normal map must not flip away from camera ray");
      }
  }

  // 2) Foreground overshoot recovery + glass see-through protection.
  {
    const MonocularEstimate est = make_est(64, 0.0f,
        [](int x, int, float& ld, Eigen::Vector3f& n, float& sky, float& val) {
          // Mildly compressed ratio (1.0 vs 2.1 for true 1.0 vs 3.0 m).
          ld = (x < 32) ? 0.0f : std::log(2.1f);
          n = {0.0f, 0.0f, -1.0f};
          sky = 0.0f;
          val = 1.0f;
        });
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    const uint32_t las_code = encode_oct({0.0f, 0.0f, -1.0f});
    std::vector<uint32_t> las_codes(96 * 96, las_code);
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x) {
        if (x >= 14 && x < 26 && y >= 42 && y < 54)
          las_depth.At<float>(y, x) = 2.8f;
        else
          las_depth.At<float>(y, x) = (x < 48) ? 1.0f : 3.0f;
      }

    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes);
    const double fg_d = double(res.verified_las_depth.At<float>(20, 20));
    const double bg_d = double(res.verified_las_depth.At<float>(20, 76));
    const double glass_d = double(res.verified_las_depth.At<float>(48, 20));
    RequireNearScalar(fg_d, 1.0, 1e-4, "Verified foreground LAS must preserve exact raw LAS depth");
    RequireNearScalar(bg_d, 3.0, 1e-4, "Verified background LAS must preserve exact raw LAS depth");
    Require(glass_d == 0.0 && res.depth_u16.At<uint16_t>(48, 20) == 0,
            "Glass see-through LAS patch must be rejected to 0 in sparse verified depth");
    const uint8_t* glass_rgb = &res.normal_rgb.At<uint8_t>(48, 20, 0);
    Require(glass_rgb[0] != 0 || glass_rgb[1] != 0 || glass_rgb[2] != 0,
            "Glass see-through pixel with zeroed depth must still retain decoupled monocular normal");
  }

  // 3) Disallowed mask-halo pixels still receive aligned metric_depth when need_geo_masks=true,
  //    while depth_u16 and normal_rgb stay masked to zero.
  {
    const MonocularEstimate est = make_est(64, 0.0f,
        [](int, int, float& ld, Eigen::Vector3f& n, float& sky, float& val) {
          ld = 0.0f;
          n = {0.0f, 0.0f, -1.0f};
          sky = 0.0f;
          val = 1.0f;
        });
    Image halo_allowed = Image::Create(96, 96, 1, PixelType::U8, false);
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x) {
        const bool in_halo = (x >= 40 && x < 56 && y >= 40 && y < 56);
        halo_allowed.At<uint8_t>(y, x) = in_halo ? 0 : 255;
        las_depth.At<float>(y, x) = in_halo ? 0.0f : 2.5f;
      }

    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, halo_allowed, &las_depth, nullptr, true);
    const float halo_md = res.metric_depth.At<float>(48, 48);
    Require(std::abs(halo_md - 2.5f) < 0.1f,
            "Disallowed halo pixel must retain aligned metric_depth when need_geo_masks=true");
    Require(res.depth_u16.At<uint16_t>(48, 48) == 0,
            "Disallowed halo pixel must remain zero in depth_u16");
    const uint8_t* halo_rgb = &res.normal_rgb.At<uint8_t>(48, 48, 0);
    Require(halo_rgb[0] == 0 && halo_rgb[1] == 0 && halo_rgb[2] == 0,
            "Disallowed halo pixel must remain zero in normal_rgb");

    const MonocularSsiResult res_no_inv =
        EncodeSupervisionMaps(lens, est, halo_allowed, &las_depth, nullptr, false);
    Require(res_no_inv.metric_depth.At<float>(48, 48) == 0.0f,
            "Disallowed pixel should be skipped when need_geo_masks=false");
  }
}

void TestRecolorPlyDiffuseRejectsSkyCorner() {
  const fs::path tmp_dir =
      fs::temp_directory_path() / ("geosunpre_recolor_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(tmp_dir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};

  Reconstruction model;
  for (int c = 0; c < 2; ++c) {
    Camera cam;
    cam.label = c == 0 ? "L" : "R";
    cam.width = 64;
    cam.height = 64;
    cam.params = {40.0, 40.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
    cam.principal_offset = {0.0, 0.0};
    model.cameras[c] = cam;
  }

  std::array<PhotometricCamGrid, 2> grids{};
  for (int c = 0; c < 2; ++c) {
    grids[c].width = 32;
    grids[c].height = 32;
    grids[c].scale_x = 0.5;
    grids[c].scale_y = 0.5;
  }

  // Point X = (0, 0, 5). For a view with world-to-camera translation (x_c, 0, 0) and identity rotation,
  // camera X in cam0 is x_c, so px.x = 32 + 40*(x_c/5) = 32 + 8*x_c,
  // and grid u = px.x * 0.5 - 0.5 = 15.5 + 4*x_c.
  // Set up 4 views at x_c = 0.05 (u=15.7 -> corners x0=15,16):
  //   views 0..2: pure interior foreground (weight=255, green (20,160,40))
  //   view 3: same green except corner (16, 15) is masked sky (weight=0, white (255,255,255))
  // Plus a 4th pure interior view at x_c = -0.35 (u=14.3 -> corners 14,15, pure green)
  // so 4 total views exist and trimming can never be polluted by view 3.
  const std::array<double, 4> x_offsets{0.05, 0.15, -0.35, 0.05};
  std::vector<DiffuseViewRecord> records;
  model.images.resize(4);
  for (uint32_t i = 0; i < 4; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(x_offsets[i], 0.0, 0.0));

    DiffuseViewRecord rec;
    rec.image_id = i;
    rec.camera_id = 0;
    rec.depth = Image::Create(32, 32, 1, PixelType::F32, false);
    rec.diffuse_weight = Image::Create(32, 32, 1, PixelType::U8, false);
    rec.srgb_cal = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        rec.depth.At<float>(y, x) = 5.0f;
        rec.diffuse_weight.At<uint8_t>(y, x) = 255;
        uint8_t* rgb = &rec.srgb_cal.At<uint8_t>(y, x, 0);
        rgb[0] = 20;
        rgb[1] = 160;
        rgb[2] = 40;
      }
    }
    if (i == 3) {
      // Bright white sky cell at corner (x=16, y=15) right next to u=15.7, v=15.5.
      rec.diffuse_weight.At<uint8_t>(15, 16) = 0;
      uint8_t* sky = &rec.srgb_cal.At<uint8_t>(15, 16, 0);
      sky[0] = 255;
      sky[1] = 255;
      sky[2] = 255;
    }
    records.push_back(std::move(rec));
  }

  // Also add one view where all 4 views have sky corner (0) to verify rejection when <3 valid views remain:
  // First test 3 clean + 1 contaminated-corner view -> recolored_points == 1, color stays green (20,160,40).
  const fs::path views_path = tmp_dir / "diffuse_views.bin";
  WriteDiffuseViewsArchive(views_path, grids, records);

  const fs::path ply_path = tmp_dir / "points3D.ply";
  {
    std::ofstream out(ply_path, std::ios::binary);
    out << "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property float nx\nproperty float ny\nproperty float nz\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n";
    const float xyz_n[6]{0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t init_rgb[3]{9, 9, 9};
    out.write(reinterpret_cast<const char*>(xyz_n), sizeof(xyz_n));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
  }

  const Json report = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report.at("recolored_points").get<uint64_t>() == 1,
          "Expected 3 clean interior views to recolor the point");

  // Verify the contaminated view 3 (which would raise R and B) was rejected.
  std::ifstream in(ply_path, std::ios::binary);
  std::string line;
  while (std::getline(in, line)) {
    if (line == "end_header")
      break;
  }
  in.seekg(24, std::ios::cur);
  uint8_t rgb_out[3]{};
  in.read(reinterpret_cast<char*>(rgb_out), 3);
  Require(std::abs(int(rgb_out[0]) - 20) <= 2 &&
              std::abs(int(rgb_out[1]) - 160) <= 2 &&
              std::abs(int(rgb_out[2]) - 40) <= 2,
          "Sky corner cell must not bleed into RecolorPlyDiffuse color");

  // Now taint one more view so only 2 clean views remain -> point must keep fallback color instead of blending sky.
  records[0].diffuse_weight.At<uint8_t>(15, 16) = 0;
  records[0].srgb_cal.At<uint8_t>(15, 16, 0) = 255;
  records[0].srgb_cal.At<uint8_t>(15, 16, 1) = 255;
  records[0].srgb_cal.At<uint8_t>(15, 16, 2) = 255;
  WriteDiffuseViewsArchive(views_path, grids, records);
  const Json report2 = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report2.at("recolored_points").get<uint64_t>() == 0,
          "Point should not be recolored when <3 views have 4 valid bilinear corners");
}

void TestRecolorPlyDiffuseThinWallSingleSideHemisphere() {
  const fs::path tmp_dir =
      fs::temp_directory_path() /
      ("geosunpre_thinwall_recolor_" +
       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(tmp_dir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};

  Reconstruction model;
  for (int c = 0; c < 2; ++c) {
    Camera cam;
    cam.label = c == 0 ? "L" : "R";
    cam.width = 64;
    cam.height = 64;
    cam.params = {40.0, 40.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
    cam.principal_offset = {0.0, 0.0};
    model.cameras[c] = cam;
  }
  std::array<PhotometricCamGrid, 2> grids{};
  for (int c = 0; c < 2; ++c) {
    grids[c].width = 32;
    grids[c].height = 32;
    grids[c].scale_x = 0.5;
    grids[c].scale_y = 0.5;
  }

  // 3 cm thin wall: front surface at z = +0.015 (white), back surface at z = -0.015 (dark blue).
  // 3 front cameras at (x_i, 0, +3.0) looking toward -Z; 3 back cameras at (x_i, 0, -3.0) looking toward +Z.
  std::vector<DiffuseViewRecord> records;
  model.images.resize(6);
  const std::array<double, 3> x_pos{-0.15, 0.0, 0.15};
  const Eigen::Quaterniond q_front(Eigen::AngleAxisd(Pi, Eigen::Vector3d::UnitX()));
  const Eigen::Quaterniond q_back = Eigen::Quaterniond::Identity();
  for (uint32_t i = 0; i < 6; ++i) {
    const bool is_front = (i < 3);
    const Eigen::Quaterniond q = is_front ? q_front : q_back;
    const Eigen::Vector3d C(x_pos[i % 3], 0.0, is_front ? 3.0 : -3.0);
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(q, -(q * C));

    DiffuseViewRecord rec;
    rec.image_id = i;
    rec.camera_id = 0;
    rec.depth = Image::Create(32, 32, 1, PixelType::F32, false);
    rec.diffuse_weight = Image::Create(32, 32, 1, PixelType::U8, false);
    rec.srgb_cal = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        rec.depth.At<float>(y, x) = 2.985f;
        rec.diffuse_weight.At<uint8_t>(y, x) = 255;
        uint8_t* rgb = &rec.srgb_cal.At<uint8_t>(y, x, 0);
        if (is_front) {
          rgb[0] = 235;
          rgb[1] = 235;
          rgb[2] = 235;
        } else {
          rgb[0] = 20;
          rgb[1] = 60;
          rgb[2] = 220;
        }
      }
    }
    records.push_back(std::move(rec));
  }

  const fs::path views_path = tmp_dir / "diffuse_views.bin";
  WriteDiffuseViewsArchive(views_path, grids, records);

  const fs::path ply_path = tmp_dir / "points3D.ply";
  {
    std::ofstream out(ply_path, std::ios::binary);
    out << "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property float nx\nproperty float ny\nproperty float nz\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n";
    const float v0[6]{0.0f, 0.0f, 0.015f, 0.0f, 0.0f, 0.0f};
    const float v1[6]{0.0f, 0.0f, -0.015f, 0.0f, 0.0f, 0.0f};
    const uint8_t init_rgb[3]{100, 100, 100};
    out.write(reinterpret_cast<const char*>(v0), sizeof(v0));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
    out.write(reinterpret_cast<const char*>(v1), sizeof(v1));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
  }

  const Json report = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report.at("recolored_points").get<uint64_t>() == 2,
          "Expected both front and back thin-wall vertices to recolor");

  std::ifstream in(ply_path, std::ios::binary);
  std::string line;
  while (std::getline(in, line)) {
    if (line == "end_header")
      break;
  }
  uint8_t rgb0[3]{}, rgb1[3]{};
  in.seekg(24, std::ios::cur);
  in.read(reinterpret_cast<char*>(rgb0), 3);
  in.seekg(24, std::ios::cur);
  in.read(reinterpret_cast<char*>(rgb1), 3);
  Require(rgb0[0] > 220 && rgb0[1] > 220 && rgb0[2] > 220 && std::abs(int(rgb0[2]) - int(rgb0[0])) < 10,
          "Thin-wall front vertex must stay white without back-side blue bleed");
  Require(rgb1[0] < 35 && rgb1[2] > 200,
          "Thin-wall back vertex must stay blue without front-side white bleed");
}

void TestCameraCalibInputsAndValidation() {
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path tmp = fs::temp_directory_path() / ("geosunpre_ut_calib_" + std::to_string(tick));
  fs::create_directories(tmp / "photos");

  auto write_text = [](const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
  };

  // Write minimal valid 32x32 JPEGs and matching navigation/camerapos/las-stub?
  // First verify SceneInputs JSON roundtrip and mutual-exclusion / validation in ReadScene.
  SceneInputs orig;
  orig.camera_calib = tmp / "calib.json";
  orig.photos = {tmp / "photos"};
  orig.camera_positions = tmp / "cam.txt";
  orig.navigation = tmp / "pos.txt";
  orig.enh = tmp / "enh.txt";
  orig.las = tmp / "cloud.las";
  const Json j = orig.ToJson();
  Require(j.contains("camera_calib") && j.at("project").get<std::string>().empty(),
          "SceneInputs::ToJson should record camera_calib");
  const SceneInputs back = SceneInputs::FromJson(j);
  Require(back.camera_calib == orig.camera_calib, "SceneInputs::FromJson camera_calib mismatch");

  // Legacy SceneInputs JSON without camera_calib must still parse cleanly.
  Json legacy = j;
  legacy.erase("camera_calib");
  legacy["project"] = (tmp / "test.pro").u8string();
  const SceneInputs legacy_back = SceneInputs::FromJson(legacy);
  Require(legacy_back.camera_calib.empty() && legacy_back.project == tmp / "test.pro",
          "Legacy SceneInputs::FromJson failed");

  // Verify ReadScene rejects specifying both project and camera_calib, or neither.
  bool threw_both = false;
  try {
    SceneInputs both = orig;
    both.project = tmp / "test.pro";
    (void)ReadScene(both);
  } catch (const std::runtime_error&) {
    threw_both = true;
  }
  Require(threw_both, "ReadScene should reject specifying both project and camera_calib");

  // Verify ReadScene builds identical cameras from .pro and camera_calib JSON up to CameraPos check.
  const fs::path pro_path = tmp / "scene.pro";
  const fs::path calib_path = tmp / "calib.json";
  const double px_size = 0.0024;
  const double focal = 2.7;
  const Json pro_json = {
      {"cameraDevices",
       {{"devices",
         {{{"deviceId", "camera_L"},
           {"dataBasicParams",
            {{"photoWidth", 64}, {"photoHeight", 64}, {"pixelSize", px_size}, {"focalLength", focal}}},
           {"dataSensorParams",
            {{"principalX", 0.012}, {"principalY", -0.024}, {"k1", 0.01}, {"k2", -0.002}, {"k3", 0.0003}, {"p3", -0.0001}}}},
          {{"deviceId", "camera_R"},
           {"dataBasicParams",
            {{"photoWidth", 64}, {"photoHeight", 64}, {"pixelSize", px_size}, {"focalLength", focal}}},
           {"dataSensorParams",
            {{"principalX", -0.01}, {"principalY", 0.015}, {"k1", 0.012}, {"k2", -0.003}, {"k3", 0.0004}, {"p3", -0.0002}}}}}}}}};
  const Json calib_json = {
      {"left",
       {{"photo_width", 64},
        {"photo_height", 64},
        {"pixel_size", px_size},
        {"focal_length", focal},
        {"principal_x", 0.012},
        {"principal_y", -0.024},
        {"k1", 0.01},
        {"k2", -0.002},
        {"k3", 0.0003},
        {"p3", -0.0001}}},
      {"right",
       {{"photo_width", 64},
        {"photo_height", 64},
        {"pixel_size", px_size},
        {"focal_length", focal},
        {"principal_x", -0.01},
        {"principal_y", 0.015},
        {"k1", 0.012},
        {"k2", -0.003},
        {"k3", 0.0004},
        {"p3", -0.0002}}}};
  WriteJson(pro_path, pro_json);
  WriteJson(calib_path, calib_json);

  Image img;
  img.width = 64;
  img.height = 64;
  img.channels = 3;
  img.type = PixelType::U8;
  img.bytes.assign(size_t(64) * 64 * 3, uint8_t(120));
  std::ostringstream cam_pos;
  for (int i = 0; i < 4; ++i) {
    const std::string side = (i % 2 == 0) ? "L" : "R";
    const std::string fname = "2300-100-00" + std::to_string(i) + "_000" + std::to_string(i) + "-" + side + ".JPG";
    WriteImage(tmp / "photos" / fname, img.View());
    cam_pos << fname << " 0 2300 " << (100.0 + i) << " " << i << " 0 0 1 0 0 0\n";
  }
  write_text(orig.camera_positions, cam_pos.str());
  write_text(orig.navigation, "2300 99.0 0 0 0\n2300 105.0 10 0 0\n");
  write_text(orig.enh, "2300 99.0 0 0 0\n2300 105.0 10 0 0\n");
  write_text(orig.las, "stub");

  SceneInputs pro_in = orig;
  pro_in.camera_calib.clear();
  pro_in.project = pro_path;
  const Scene s_pro = ReadScene(pro_in);
  const Scene s_calib = ReadScene(orig);
  for (int side = 0; side < 2; ++side) {
    Require(s_pro.cameras[side].width == s_calib.cameras[side].width, "Camera width mismatch");
    Require(s_pro.cameras[side].height == s_calib.cameras[side].height, "Camera height mismatch");
    for (int k = 0; k < 8; ++k) {
      RequireNearScalar(s_pro.cameras[side].params[k], s_calib.cameras[side].params[k], 1e-12,
                        "Camera param mismatch between .pro and camera_calib");
    }
  }
  Require(s_calib.project.empty() && s_calib.sources.contains("camera_calib"),
          "camera_calib ReadScene should record camera_calib source");

  std::error_code ec;
  fs::remove_all(tmp, ec);
}

void TestSceneBundleRoundtripAndBounds() {
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path tmp = fs::temp_directory_path() / ("geosunpre_ut_bundle_" + std::to_string(tick));
  fs::create_directories(tmp);

  const fs::path min_path = tmp / "min_scene.dat";
  SceneBundle empty_bundle;
  empty_bundle.geom_point_count = 1234567ULL;
  empty_bundle.flags = SceneBundle::kFlagHasSupervision;
  WriteSceneBundle(min_path, empty_bundle);
  Require(fs::file_size(min_path) == 124ULL, "Minimal SceneBundle should be 124 bytes");

  SceneBundle loaded;
  std::string err;
  Require(TryReadSceneBundle(min_path, loaded, err),
          "TryReadSceneBundle should accept minimal 124-byte bundle: " + err);
  Require(SceneBundle::kVersion == 2u && loaded.geom_point_count == 1234567ULL &&
              (loaded.flags & SceneBundle::kFlagHasSupervision) != 0u && loaded.images.empty(),
          "Minimal v2 SceneBundle roundtrip mismatch");

  // Corrupt checksum byte and ensure rejection.
  {
    std::vector<uint8_t> bytes(124);
    std::ifstream in(min_path, std::ios::binary);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    in.close();
    bytes[10] ^= 0xff;
    const fs::path bad_crc_path = tmp / "bad_crc.dat";
    std::ofstream out(bad_crc_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    Require(!TryReadSceneBundle(bad_crc_path, loaded, err), "Corrupt checksum must fail");
  }

  // Crafted valid-checksum bundle with oversized image_count must fail cleanly without OOM.
  {
    std::vector<uint8_t> bytes(124, 0);
    const uint32_t magic = SceneBundle::kMagic;
    const uint32_t ver = SceneBundle::kVersion;
    const uint32_t fake_img_count = 1000000u;
    std::memcpy(bytes.data() + 0, &magic, 4);
    std::memcpy(bytes.data() + 4, &ver, 4);
    std::memcpy(bytes.data() + 112, &fake_img_count, 4);
    const uint64_t hash = detail::SceneBundleFnv1a64(bytes.data(), 116);
    std::memcpy(bytes.data() + 116, &hash, 8);
    const fs::path crafted_path = tmp / "crafted.dat";
    std::ofstream out(crafted_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    Require(!TryReadSceneBundle(crafted_path, loaded, err),
            "Crafted oversized image_count must fail bounds check");
  }

  std::error_code ec;
  fs::remove_all(tmp, ec);
}

void WriteSyntheticLas12Format2(const fs::path& path, const Eigen::Vector3d& origin,
                                 const Eigen::Vector3d& scale,
                                 const std::vector<LasPoint>& records) {
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  for (const auto& r : records) {
    const Eigen::Vector3d w =
        Eigen::Vector3d(r.raw[0], r.raw[1], r.raw[2]).cwiseProduct(scale) + origin;
    lo = lo.cwiseMin(w);
    hi = hi.cwiseMax(w);
  }
  if (records.empty()) {
    lo = hi = origin;
  }
  std::array<uint8_t, 227> hdr{};
  std::memcpy(hdr.data(), "LASF", 4);
  hdr[24] = 1;
  hdr[25] = 2;
  const uint16_t hdr_size = 227;
  const uint32_t offset = 227;
  const uint8_t format = 2;
  const uint16_t rec_size = 26;
  const uint32_t count = static_cast<uint32_t>(records.size());
  std::memcpy(hdr.data() + 94, &hdr_size, 2);
  std::memcpy(hdr.data() + 96, &offset, 4);
  hdr[104] = format;
  std::memcpy(hdr.data() + 105, &rec_size, 2);
  std::memcpy(hdr.data() + 107, &count, 4);
  for (int i = 0; i < 3; ++i) {
    std::memcpy(hdr.data() + 131 + 8 * i, &scale[i], 8);
    std::memcpy(hdr.data() + 155 + 8 * i, &origin[i], 8);
    std::memcpy(hdr.data() + 179 + 16 * i, &hi[i], 8);
    std::memcpy(hdr.data() + 187 + 16 * i, &lo[i], 8);
  }
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  Require(bool(out), "Failed to open synthetic LAS output");
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  for (const auto& r : records) {
    std::array<uint8_t, 26> rec{};
    for (int j = 0; j < 3; ++j)
      std::memcpy(rec.data() + 4 * j, &r.raw[j], 4);
    rec[15] = r.classification;
    for (int j = 0; j < 3; ++j)
      std::memcpy(rec.data() + 20 + 2 * j, &r.rgb[j], 2);
    out.write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size()));
  }
  out.close();
  Require(bool(out), "Failed to flush synthetic LAS output");
}

void TestLasReachCacheBitExactPlyParity() {
  const fs::path tmp = fs::temp_directory_path() / "geosunpre_unit_las_reach_parity";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  const Eigen::Vector3d origin(10.0, -5.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& world) -> std::array<int32_t, 3> {
    return {static_cast<int32_t>(std::llround((world.x() - origin.x()) / scale.x())),
            static_cast<int32_t>(std::llround((world.y() - origin.y()) / scale.y())),
            static_cast<int32_t>(std::llround((world.z() - origin.z()) / scale.z()))};
  };

  std::vector<LasPoint> records;
  for (int i = 0; i < 40; ++i) {
    LasPoint p{};
    p.raw = to_raw(Eigen::Vector3d(-1.5 + 0.1 * (i % 8), -1.0 + 0.4 * (i / 8), 5.0 + 0.5 * i));
    p.classification = 2;
    p.rgb = {static_cast<uint16_t>(1000 + 300 * i), static_cast<uint16_t>(40000 - 200 * i),
             static_cast<uint16_t>(2500 + 150 * i)};
    records.push_back(p);
  }
  for (int i = 0; i < 10; ++i) {
    LasPoint noise{};
    noise.raw = to_raw(Eigen::Vector3d(0.2 * i, 0.0, 8.0));
    noise.classification = 7;
    noise.rgb = {65535, 0, 0};
    records.push_back(noise);

    LasPoint withheld{};
    withheld.raw = to_raw(Eigen::Vector3d(-0.2 * i, 0.3, 9.0));
    withheld.classification = 128;
    withheld.rgb = {0, 65535, 0};
    records.push_back(withheld);
  }
  // Behind camera (culled by frustum, inside reach_bounds)
  for (int i = 0; i < 10; ++i) {
    LasPoint behind{};
    behind.raw = to_raw(Eigen::Vector3d(0.1 * i, -0.2 * i, -25.0));
    behind.classification = 2;
    behind.rgb = {500, 600, 700};
    records.push_back(behind);
  }
  // Beyond MaxDepth + 2.5 m (out of reach)
  for (int i = 0; i < 15; ++i) {
    LasPoint far_pt{};
    far_pt.raw = to_raw(Eigen::Vector3d(0.3 * i, 0.1 * i, 150.0));
    far_pt.classification = 2;
    far_pt.rgb = {800, 900, 1000};
    records.push_back(far_pt);
  }

  const fs::path las_path = tmp / "parity.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  ModelImage img;
  img.camera = 0;
  img.registered = true;
  img.pose = Pose{};
  model.images.push_back(std::move(img));

  const fs::path ply_direct = tmp / "direct.ply";
  const Json report_direct = ExportLasPly(las_path, header, ply_direct, 0.25, &model);

  const fs::path coords_cache = tmp / "reach_coords.cache";
  const fs::path rgb_cache = tmp / "reach_rgb.cache";
  {
    auto reach = std::make_unique<LasReachData>();
    reach->coordinates_file = coords_cache;
    reach->rgb_file = rgb_cache;
    reach->source_metadata = FileMetadata(las_path);
    reach->total_records = header.count;
    reach->has_rgb = true;

    std::ofstream c_out(coords_cache, std::ios::binary);
    std::ofstream r_out(rgb_cache, std::ios::binary);
    const double reach_m = 68.035;
    for (const auto& p : records) {
      if (!KeepLasPoint(p)) {
        ++reach->excluded_count;
        continue;
      }
      const Eigen::Vector3d w = LasCoordinates(header, p);
      if (w.cwiseAbs().maxCoeff() > reach_m) {
        ++reach->out_of_reach_count;
        continue;
      }
      c_out.write(reinterpret_cast<const char*>(p.raw.data()),
                  static_cast<std::streamsize>(sizeof(p.raw)));
      r_out.write(reinterpret_cast<const char*>(p.rgb.data()),
                  static_cast<std::streamsize>(sizeof(p.rgb)));
      ++reach->kept_count;
    }
    c_out.close();
    r_out.close();
    Require(bool(c_out) && bool(r_out), "Failed to write reach cache fixture");

    const fs::path ply_cached = tmp / "cached.ply";
    const Json report_cached =
        ExportLasPly(las_path, header, ply_cached, 0.25, &model, {}, {}, reach.get());

    auto read_bytes = [](const fs::path& p) {
      std::ifstream in(p, std::ios::binary);
      return std::vector<char>(std::istreambuf_iterator<char>(in), {});
    };
    const auto b_direct = read_bytes(ply_direct);
    const auto b_cached = read_bytes(ply_cached);
    Require(!b_direct.empty() && b_direct == b_cached,
            "Cached ExportLasPly must produce byte-identical PLY to direct ScanLas");
    Require(report_direct.at("points") == report_cached.at("points") &&
                report_direct.at("accepted_records") == report_cached.at("accepted_records") &&
                report_direct.at("excluded_withheld_or_noise") ==
                    report_cached.at("excluded_withheld_or_noise") &&
                report_direct.at("culled_out_of_view") == report_cached.at("culled_out_of_view") &&
                report_direct.at("rgb_encoding") == report_cached.at("rgb_encoding"),
            "Cached ExportLasPly report counts must match direct ScanLas");
    Require(fs::exists(coords_cache) && fs::exists(rgb_cache),
            "Cache files should exist until LasReachData destructs");
  }
  Require(!fs::exists(coords_cache) && !fs::exists(rgb_cache),
          "~LasReachData must delete temporary cache files on destruction");

  fs::remove_all(tmp, ec);
}

void TestLasRecheckMatchesBruteForce() {
  const fs::path tmp = fs::temp_directory_path() / "geosunpre_unit_las_recheck";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  const Eigen::Vector3d las_origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d las_scale(0.001, 0.001, 0.001);
  std::mt19937 rng(20261208);
  std::uniform_real_distribution<double> xy_dist(-6.0, 6.0);
  std::uniform_real_distribution<double> z_dist(-2.0, 4.0);

  std::vector<LasPoint> records;
  std::vector<Eigen::Vector3d> valid_world;
  for (int i = 0; i < 200; ++i) {
    LasPoint p{};
    const double x = xy_dist(rng), y = xy_dist(rng), z = z_dist(rng);
    p.raw = {static_cast<int32_t>(std::llround(x / las_scale.x())),
             static_cast<int32_t>(std::llround(y / las_scale.y())),
             static_cast<int32_t>(std::llround(z / las_scale.z()))};
    if (i % 10 == 0)
      p.classification = 7;
    else if (i % 15 == 0)
      p.classification = 128;
    else
      p.classification = 2;
    records.push_back(p);
    if (KeepLasPoint(p)) {
      valid_world.emplace_back(p.raw[0] * las_scale.x(), p.raw[1] * las_scale.y(),
                               p.raw[2] * las_scale.z());
    }
  }

  const fs::path las_path = tmp / "recheck.las";
  WriteSyntheticLas12Format2(las_path, las_origin, las_scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  const Eigen::Vector3d query_origin(1.5, -0.5, 0.2);
  const double cell_size = 1.5;
  std::vector<Eigen::Vector3d> queries;
  std::vector<double> max_tol;
  // Mix near-point queries, mid-range queries, and far-away queries.
  for (size_t i = 0; i < 15; ++i) {
    const Eigen::Vector3d delta(0.12 * double(i % 5), -0.15 * double(i / 5), 0.1);
    queries.push_back((valid_world[i * 7] + delta) - query_origin);
    max_tol.push_back(i % 2 == 0 ? 0.8 : 0.05);
  }
  for (int i = 0; i < 5; ++i) {
    queries.emplace_back(2.0 + 0.5 * i, -2.0, 0.5);
    max_tol.push_back(1.2);
  }
  for (int i = 0; i < 5; ++i) {
    queries.emplace_back(80.0 + 10.0 * i, 40.0, -30.0);
    max_tol.push_back(1.0);
  }

  std::vector<double> best_dist;
  std::vector<uint8_t> resolved;
  RecheckLasSupportDistances(las_path, header, query_origin, queries, cell_size, max_tol, best_dist,
                             resolved);
  Require(best_dist.size() == queries.size() && resolved.size() == queries.size(),
          "Output vector sizes must match queries");

  for (size_t i = 0; i < queries.size(); ++i) {
    double bf = INFINITY;
    for (const auto& vw : valid_world)
      bf = std::min(bf, ((vw - query_origin) - queries[i]).norm());
    if (bf <= max_tol[i] - 1e-6) {
      Require(resolved[i] == 1, "Point within max_tol must be marked resolved");
      RequireNearScalar(best_dist[i], bf, 1e-9, "Resolved distance mismatch against brute force");
    } else if (bf > max_tol[i] + 1e-6) {
      Require(resolved[i] == 0, "Point beyond max_tol must stay unresolved");
      if (bf <= cell_size - 1e-6)
        RequireNearScalar(best_dist[i], bf, 1e-9, "Unresolved in-cell best_dist mismatch");
    }
  }

  fs::remove_all(tmp, ec);
}

void TestColmapIOBinaryRoundtrip() {
  const fs::path tmp = fs::temp_directory_path() / "geosunpre_unit_colmap_io";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp / "sparse/0");

  Scene scene;
  scene.cameras[0] = MakeFisheyeCamera(0);
  scene.cameras[1] = MakeFisheyeCamera(1);
  scene.images.resize(2);
  scene.images[0].id = 0;
  scene.images[0].camera = 0;
  scene.images[0].name = "cam0/frame_0001.jpg";
  scene.images[1].id = 1;
  scene.images[1].camera = 1;
  scene.images[1].name = "cam1/frame_0001.jpg";

  Reconstruction model;
  model.cameras = scene.cameras;
  model.images.resize(2);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose = Pose{};

  model.images[1].camera = 1;
  model.images[1].registered = true;
  const Eigen::Quaterniond q1(Eigen::AngleAxisd(0.18, Eigen::Vector3d(0.0, 1.0, 0.2).normalized()));
  const Eigen::Vector3d t1(-0.85, 0.05, 0.12);
  model.images[1].pose.params = {q1.x(), q1.y(), q1.z(), q1.w(), t1.x(), t1.y(), t1.z()};

  const std::vector<Eigen::Vector3d> pts = {
      {0.2, -0.3, 4.5},
      {-1.1, 0.7, 6.2},
      {0.8, 0.9, 5.1},
  };
  model.points.resize(pts.size());
  for (size_t pid = 0; pid < pts.size(); ++pid) {
    auto& pt = model.points[pid];
    pt.xyz = pts[pid];
    pt.color = {static_cast<uint8_t>(40 + 50 * pid), static_cast<uint8_t>(120 + 20 * pid), 210};
    double err_sum = 0.0;
    for (uint32_t img_id = 0; img_id < 2; ++img_id) {
      const Eigen::Vector3d local = model.images[img_id].pose.Apply(pt.xyz);
      const Eigen::Vector2d px = model.cameras[img_id].Project(local);
      const uint32_t feat = static_cast<uint32_t>(model.images[img_id].pixels.size());
      model.images[img_id].pixels.push_back(px);
      model.images[img_id].points.push_back(pid);
      pt.track.push_back({img_id, feat});
      err_sum += (model.cameras[img_id].Project(local) - px).norm();
    }
    pt.error = err_sum / double(pt.track.size());
  }

  WriteColmap(tmp / "sparse/0", scene, model);

  Scene scene_in;
  ShutterMotion unused_motion;
  const Reconstruction loaded = ReadColmap(tmp / "sparse/0", scene_in, nullptr, unused_motion);
  Require(loaded.cameras.size() == 2 && loaded.images.size() == 2 && loaded.points.size() == 3,
          "COLMAP roundtrip count mismatch");
  for (int c = 0; c < 2; ++c) {
    Require(loaded.cameras[c].width == model.cameras[c].width &&
                loaded.cameras[c].height == model.cameras[c].height,
            "COLMAP camera size mismatch");
    for (int k = 0; k < 8; ++k)
      RequireNearScalar(loaded.cameras[c].params[k], model.cameras[c].params[k], 1e-9,
                        "COLMAP camera param mismatch");
  }
  for (size_t i = 0; i < 2; ++i) {
    Require(scene_in.images[i].name == scene.images[i].name &&
                loaded.images[i].camera == model.images[i].camera &&
                loaded.images[i].pixels.size() == model.images[i].pixels.size(),
            "COLMAP image metadata mismatch");
    for (int j = 0; j < 7; ++j)
      RequireNearScalar(loaded.images[i].pose.params[j], model.images[i].pose.params[j], 1e-9,
                        "COLMAP pose param mismatch");
    for (size_t k = 0; k < model.images[i].pixels.size(); ++k) {
      RequireNear(loaded.images[i].pixels[k], model.images[i].pixels[k], 1e-9,
                  "COLMAP pixel coordinate mismatch");
    }
  }
  for (size_t p = 0; p < pts.size(); ++p) {
    RequireNear(loaded.points[p].xyz, model.points[p].xyz, 1e-9, "COLMAP 3D point mismatch");
    Require(loaded.points[p].track.size() == 2, "COLMAP track length mismatch");
  }

  ShutterMotion rs;
  rs.axis = true;
  rs.readout = {0.022, 0.021};
  rs.rotation = {Eigen::Vector3d(0.01, -0.02, 0.005), Eigen::Vector3d(-0.015, 0.01, 0.008)};
  rs.velocity = {Eigen::Vector3d(3.0, -0.5, 0.2), Eigen::Vector3d(2.8, 0.4, -0.1)};
  const Json rs_json = DeliveryShutterJson(scene, model, rs);
  const ShutterMotion rs_loaded = DeliveryShutterFromJson(rs_json, scene_in, loaded);
  Require(rs_loaded.axis == rs.axis, "DeliveryShutter axis mismatch");
  RequireNearScalar(rs_loaded.readout[0], rs.readout[0], 1e-9, "DeliveryShutter readout[0]");
  RequireNearScalar(rs_loaded.readout[1], rs.readout[1], 1e-9, "DeliveryShutter readout[1]");
  for (size_t i = 0; i < 2; ++i) {
    RequireNear(rs_loaded.rotation[i], rs.rotation[i], 1e-9, "DeliveryShutter rotation");
    RequireNear(rs_loaded.velocity[i], rs.velocity[i], 1e-9, "DeliveryShutter velocity");
  }

  fs::remove_all(tmp, ec);
}

void TestGpuSelectionAutoAndInvalidIndex() {
  const CudaDeviceSelection sel = SelectCudaDevice(std::nullopt, 0);
  Require(sel.device_count >= 1, "Expected at least one CUDA device");
  Require(sel.device_index >= 0 && sel.device_index < sel.device_count,
          "Auto-selected CUDA device index out of range");
  Require(ActiveCudaDevice() == sel.device_index,
          "ActiveCudaDevice did not match SelectCudaDevice result");

  const Json info = GpuInfo();
  Require(info.contains("device_index") && info.at("device_index").get<int>() == sel.device_index,
          "GpuInfo missing expected device_index");
  Require(info.contains("device_count") && info.at("device_count").get<int>() == sel.device_count,
          "GpuInfo missing expected device_count");

  bool threw_oob = false;
  try {
    (void)SelectCudaDevice(9999, 0);
  } catch (const std::exception&) {
    threw_oob = true;
  }
  Require(threw_oob, "Expected SelectCudaDevice(9999, 0) to throw");
  Require(ActiveCudaDevice() == sel.device_index,
          "Out-of-range SelectCudaDevice mutated ActiveCudaDevice");

  bool threw_neg = false;
  try {
    (void)SelectCudaDevice(-1, 0);
  } catch (const std::exception&) {
    threw_neg = true;
  }
  Require(threw_neg, "Expected SelectCudaDevice(-1, 0) to throw");
  Require(ActiveCudaDevice() == sel.device_index,
          "Negative SelectCudaDevice mutated ActiveCudaDevice");
}

void TestImageCodecColorRgbAndFastPngFilter() {
  TempDirGuard tmp("codec_rgb_fast_png");
  Image bgr = Image::Create(48, 32, 3, PixelType::U8, false);
  for (int y = 0; y < bgr.height; ++y) {
    for (int x = 0; x < bgr.width; ++x) {
      bgr.At<uint8_t>(y, x, 0) = uint8_t(20 + x * 4);
      bgr.At<uint8_t>(y, x, 1) = uint8_t(50 + y * 5);
      bgr.At<uint8_t>(y, x, 2) = uint8_t(210 - x * 3);
    }
  }
  const fs::path jpg_path = tmp.path / "test.jpg";
  WriteImage(jpg_path, bgr);
  const Image dec_bgr = ReadImage(jpg_path, ImageReadMode::Color);
  const Image dec_rgb = ReadImage(jpg_path, ImageReadMode::ColorRgb);
  Require(dec_bgr.width == 48 && dec_bgr.height == 32 && dec_bgr.channels == 3,
          "Color decode shape mismatch");
  Require(dec_rgb.width == 48 && dec_rgb.height == 32 && dec_rgb.channels == 3,
          "ColorRgb decode shape mismatch");
  for (int y = 0; y < dec_bgr.height; ++y) {
    for (int x = 0; x < dec_bgr.width; ++x) {
      Require(dec_rgb.At<uint8_t>(y, x, 0) == dec_bgr.At<uint8_t>(y, x, 2) &&
                  dec_rgb.At<uint8_t>(y, x, 1) == dec_bgr.At<uint8_t>(y, x, 1) &&
                  dec_rgb.At<uint8_t>(y, x, 2) == dec_bgr.At<uint8_t>(y, x, 0),
              "ColorRgb must match exact channel-swapped Color decode");
    }
  }

  Image u8_gray = Image::Create(37, 23, 1, PixelType::U8, false);
  Image u16_gray = Image::Create(29, 19, 1, PixelType::U16, false);
  for (int y = 0; y < u8_gray.height; ++y)
    for (int x = 0; x < u8_gray.width; ++x)
      u8_gray.At<uint8_t>(y, x) = uint8_t((y * 19 + x * 31) & 0xFF);
  for (int y = 0; y < u16_gray.height; ++y)
    for (int x = 0; x < u16_gray.width; ++x)
      u16_gray.At<uint16_t>(y, x) = uint16_t((y * 1307 + x * 733) & 0xFFFF);

  for (int level : {1, 6}) {
    const fs::path p_gray = tmp.path / ("g_" + std::to_string(level) + ".png");
    const fs::path p_bgr = tmp.path / ("c_" + std::to_string(level) + ".png");
    const fs::path p_u16 = tmp.path / ("d_" + std::to_string(level) + ".png");
    WriteImage(p_gray, u8_gray, level);
    WriteImage(p_bgr, bgr, level);
    WriteImage(p_u16, u16_gray, level);
    Require(ReadImage(p_gray, ImageReadMode::Gray).bytes == u8_gray.bytes,
            "U8 gray PNG lossless roundtrip mismatch");
    Require(ReadImage(p_bgr, ImageReadMode::Color).bytes == bgr.bytes,
            "U8 BGR PNG lossless roundtrip mismatch");
    Require(ReadImage(p_u16, ImageReadMode::Unchanged).bytes == u16_gray.bytes,
            "U16 gray PNG lossless roundtrip mismatch");
  }
}

void TestCropJpegMcuHeaderMatchesLibjpeg() {
  TempDirGuard tmp("jpeg_mcu");
  Image color = Image::Create(64, 48, 3, PixelType::U8, false);
  Image gray = Image::Create(64, 48, 1, PixelType::U8, false);
  for (int y = 0; y < 48; ++y) {
    for (int x = 0; x < 64; ++x) {
      color.At<uint8_t>(y, x, 0) = uint8_t(x * 3);
      color.At<uint8_t>(y, x, 1) = uint8_t(y * 4);
      color.At<uint8_t>(y, x, 2) = 120;
      gray.At<uint8_t>(y, x) = uint8_t(x + y);
    }
  }
  const fs::path c_path = tmp.path / "color.jpg";
  const fs::path g_path = tmp.path / "gray.jpg";
  WriteImage(c_path, color);
  WriteImage(g_path, gray);
  Require(JpegMcuSize(c_path) == 16, "Expected 4:2:0 color JPEG MCU size == 16");
  Require(JpegMcuSize(g_path) == 8, "Expected 1ch grayscale JPEG MCU size == 8");
}

void TestCropVignettingMapMatchesLut() {
  TempDirGuard tmp("vig_map");
  Image src = Image::Create(64, 64, 3, PixelType::U8, false);
  for (int y = 0; y < 64; ++y) {
    for (int x = 0; x < 64; ++x) {
      src.At<uint8_t>(y, x, 0) = uint8_t(60 + (x * 120) / 64);
      src.At<uint8_t>(y, x, 1) = uint8_t(70 + (y * 120) / 64);
      src.At<uint8_t>(y, x, 2) = uint8_t(150 - (x * 60) / 64);
    }
  }
  const fs::path src_path = tmp.path / "src.jpg";
  WriteImage(src_path, src);

  PhotometricCorrection corr;
  corr.source_camera.width = 64;
  corr.source_camera.height = 64;
  corr.source_camera.params = {40.0, 40.0, 32.0, 32.0, 0.02, -0.005, 0.0, 0.0};
  corr.vig_coeffs_rgb = {{{-0.25, 0.08, -0.02}, {-0.22, 0.07, -0.01}, {-0.28, 0.09, -0.02}}};
  corr.wb_gains = {1.08, 1.0, 0.94};
  corr.pixel_ev_shift = 0.25;

  const CropWindow win{8, 12, 48, 36};
  const VignettingLut lut = BuildVignettingLut(corr.source_camera, corr.vig_coeffs_rgb);
  const VignettingMap map =
      BuildVignettingMap(corr.source_camera, corr.vig_coeffs_rgb, win, &lut);
  Require(map.width == win.width && map.height == win.height &&
              map.inv_vig_rgb.size() == static_cast<size_t>(win.width * win.height * 3),
          "VignettingMap shape mismatch");

  const fs::path out_lut = tmp.path / "out_lut.jpg";
  const fs::path out_map = tmp.path / "out_map.jpg";
  ExportNormalizedJpeg(src_path, out_lut, win, corr, 95, &lut, nullptr);
  ExportNormalizedJpeg(src_path, out_map, win, corr, 95, &lut, &map);

  auto read_all = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read normalized output JPEG");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  Require(read_all(out_lut) == read_all(out_map),
          "VignettingMap normalized JPEG must be bit-identical to VignettingLut output");
}

void TestSupervisionFootprintOrMatchesAreaResize() {
  auto check_ratio = [](int src_w, int src_h, int dst_w, int dst_h) {
    Image mask = Image::Create(src_w, src_h, 1, PixelType::U8, true);
    Image f32 = Image::Create(src_w, src_h, 1, PixelType::F32, true);
    std::mt19937 rng(42 + src_w * 7 + dst_w);
    for (int y = 0; y < src_h; ++y) {
      for (int x = 0; x < src_w; ++x) {
        if ((rng() % 13) == 0 ||
            (x > src_w / 3 && x < src_w / 2 && y > src_h / 4 && y < src_h / 2)) {
          mask.At<uint8_t>(y, x) = 255;
          f32.At<float>(y, x) = 1.0f;
        }
      }
    }
    const Image fast = DownsampleMaskAnyOr(mask, dst_w, dst_h);
    const Image ref_area = Resize(f32, dst_w, dst_h, ResizeMode::Area);
    Require(fast.width == dst_w && fast.height == dst_h && fast.channels == 1,
            "DownsampleMaskAnyOr output shape mismatch");
    for (int y = 0; y < dst_h; ++y) {
      for (int x = 0; x < dst_w; ++x) {
        const uint8_t expected = ref_area.At<float>(y, x) > 0.f ? 255 : 0;
        Require(fast.At<uint8_t>(y, x) == expected,
                "DownsampleMaskAnyOr deviated from reference Area > 0 at (" + std::to_string(x) +
                    "," + std::to_string(y) + ")");
      }
    }
  };
  check_ratio(64, 64, 16, 16);
  check_ratio(53, 47, 19, 17);
}

void TestSupervisionIndoorOutOfBoxMapsStaticOnlyToIgnore() {
  Image grid = Image::Create(8, 8, 1, PixelType::U8, true);
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 4; ++x)
      grid.At<uint8_t>(y, x) = 255;
  }
  Image mask = Image::Create(16, 16, 1, PixelType::U8, false);
  for (int y = 0; y < 16; ++y) {
    for (int x = 0; x < 16; ++x)
      mask.At<uint8_t>(y, x) = (x == 0 && y == 0) ? 0 : 255;
  }
  const uint64_t ignored = ApplyIndoorOutOfBoxGridToMask(grid, mask);
  Require(ignored > 0, "Expected indoor OOB grid to ignore static pixels");
  Require(mask.At<uint8_t>(0, 0) == 0, "Original 0 pixel must stay 0");
  Require(mask.At<uint8_t>(2, 2) == 0, "Covered static 255 pixel must become 0");
  Require(mask.At<uint8_t>(14, 14) == 255, "Uncovered static 255 pixel must remain 255");
  for (size_t i = 0; i < mask.Pixels(); ++i) {
    const uint8_t v = mask.bytes[i];
    Require(v == 0 || v == 255, "Indoor mask must remain strictly {0, 255}");
  }
}

void TestSupervisionOutdoorBelowHorizonNoLasValleyGuard() {
  Pose pose;
  pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());
  RoiCropBox box;
  box.valid = true;
  box.min = Eigen::Vector3d(-40.0, -40.0, -10.0);
  box.max = Eigen::Vector3d(40.0, 40.0, 20.0);
  box.yaw_rad = 0.0;

  auto dir_z = [](double z) { return Eigen::Vector3d(std::sqrt(1.0 - z * z), 0.0, z); };
  // 1. Steep downward no-LAS road must remain Solid Keep (255).
  Require(!IsDistantNoLasBelowHorizon(pose, dir_z(-0.50), 0.f, false, 30.f, &box),
          "Steep downward road must remain solid");
  // 2. Shallow below-horizon with raw LAS hit must remain Solid Keep (255).
  Require(!IsDistantNoLasBelowHorizon(pose, dir_z(-0.15), 25.f, false, 25.f, &box),
          "Below-horizon with LAS hit must remain solid");
  // 3. Shallow below-horizon near foreground without LAS must remain Solid Keep (255).
  Require(!IsDistantNoLasBelowHorizon(pose, dir_z(-0.15), 0.f, false, 6.f, &box),
          "Near foreground without LAS must remain solid");
  // 4. Shallow below-horizon distant valley without LAS (or invalid monocular depth) must stay Transition (192).
  Require(IsDistantNoLasBelowHorizon(pose, dir_z(-0.15), 0.f, false, 25.f, &box),
          "Distant no-LAS valley below horizon must stay in Transition band");
  Require(IsDistantNoLasBelowHorizon(pose, dir_z(-0.15), 0.f, true, 0.f, &box),
          "Invalid monocular no-LAS valley below horizon must stay in Transition band");
}

void TestSupervisionLasSolidBridgesCloseWallsGuardsGlassAndFoliage() {
  // 128x128 synthetic supervision grid (f = 320 px, matching 1024-grid fisheye):
  //   Region A [8..56, 8..56]: close solid vertical wall at d = 2.0 m with 2-px sparse LAS
  //     scanline gaps (every 2nd pixel has a LAS hit = 25% density) + smooth metric_depth.
  //     Must be classified Solid (255) across its interior (no Swiss-cheese holes!).
  //   Region B [12..52, 68..116]: black glass window [22..42, 78..106) embedded in a 2.0 m wall:
  //     smooth metric_depth at 2.0 m, through-glass LAS returns (d=6.5 m) + stray dust at 2.0 m.
  //     Entire glass pane [22..42, 78..106) and wall-to-glass border x=77 must stay Transition (0)!
  //   Region C [72..116, 8..56]: tree foliage canopy with alternating leaf/background depths
  //     (3.0 m vs 8.0 m) + scattered LAS returns. Must stay Transition (0)!
  //   Region D [72..116, 72..116]: far smooth building facade at 15.0 m with NO LAS returns.
  //     Must stay Transition (0)!
  constexpr int W = 128, H = 128;
  Image las = Image::Create(W, H, 1, PixelType::F32, true);
  Image md = Image::Create(W, H, 1, PixelType::F32, true);
  Image inv = Image::Create(W, H, 1, PixelType::U8, true);

  // Region A: Close solid wall (d = 2.0 m, smooth slope, LAS hit on even (x, y) -> 25% density,
  // every single pixel has 0-valued raw LAS neighbors so old 3x3 las_cont produces 0% Solid!).
  for (int y = 8; y < 56; ++y) {
    for (int x = 8; x < 56; ++x) {
      const float d = 2.0f + 0.005f * float(x - 32);
      md.At<float>(y, x) = d;
      if ((x % 2 == 0) && (y % 2 == 0))
        las.At<float>(y, x) = d + 0.01f;
    }
  }

  // Region B: Glass window (d = 2.0 m smooth monocular depth, surrounded by solid wall frame,
  // interior [22..42, 78..106) has through-glass LAS hits at 6.5 m + occasional stray dust at 2.0 m).
  for (int y = 12; y < 52; ++y) {
    for (int x = 68; x < 116; ++x) {
      md.At<float>(y, x) = 2.0f;
      const bool in_glass = (y >= 22 && y < 42 && x >= 78 && x < 106);
      if (!in_glass) {
        las.At<float>(y, x) = 2.0f;
      } else if ((x + y) % 3 == 0) {
        las.At<float>(y, x) = 6.5f;  // Laser penetrates glass to room behind!
      } else if ((x == 92 && y == 32) || (x == 79 && y == 23)) {
        las.At<float>(y, x) = 2.0f;  // Stray dust return on glass center and corner
      }
    }
  }

  // Region C: Tree foliage canopy (irregular leaf vs background depth jumps 3.0 m vs 8.0 m).
  for (int y = 72; y < 116; ++y) {
    for (int x = 8; x < 56; ++x) {
      const bool leaf = (((x / 2) + (y / 2)) % 2 == 0);
      md.At<float>(y, x) = leaf ? 3.0f : 8.0f;
      if (leaf)
        las.At<float>(y, x) = 3.0f;
    }
  }

  // Region D: Far smooth facade with zero LAS returns.
  for (int y = 72; y < 116; ++y) {
    for (int x = 72; x < 116; ++x) {
      md.At<float>(y, x) = 15.0f;
    }
  }

  const Image solid = BuildLasSolidGrid(&las, &md, inv, 320.0);
  Require(solid.width == W && solid.height == H, "Solid grid dimensions must match input");

  // 1) Close solid wall interior [16..48, 16..48] must be >= 95% Solid (old logic gives 0%!).
  int wall_tot = 0, wall_solid = 0;
  for (int y = 16; y < 48; ++y) {
    for (int x = 16; x < 48; ++x) {
      ++wall_tot;
      if (solid.At<uint8_t>(y, x) != 0)
        ++wall_solid;
    }
  }
  Require(wall_solid * 20 >= wall_tot * 19,
          "Close solid wall with sparse LAS gaps must be bridged to >= 95% Solid");

  // 2) Entire glass window [22..42, 78..106) and wall-to-glass border x=77 must stay 0% Solid.
  int glass_solid = 0;
  for (int y = 22; y < 42; ++y) {
    for (int x = 77; x < 106; ++x) {
      if (solid.At<uint8_t>(y, x) != 0)
        ++glass_solid;
    }
  }
  Require(glass_solid == 0,
          "Glass window pane and wall-to-glass border must never be promoted to Solid");

  // 3) Foliage canopy [74..114, 10..54] must stay 0% Solid.
  int foliage_solid = 0;
  for (int y = 74; y < 114; ++y) {
    for (int x = 10; x < 54; ++x) {
      if (solid.At<uint8_t>(y, x) != 0)
        ++foliage_solid;
    }
  }
  Require(foliage_solid == 0, "Depth-discontinuous foliage canopy must stay Transition");

  // 4) Far no-LAS smooth building [74..114, 74..114] must stay 0% Solid.
  int nolas_solid = 0;
  for (int y = 74; y < 114; ++y) {
    for (int x = 74; x < 114; ++x) {
      if (solid.At<uint8_t>(y, x) != 0)
        ++nolas_solid;
    }
  }
  Require(nolas_solid == 0, "No-LAS far facade must stay Transition");

  // 5) Thin 1-px line at d = 8.0 m (r = 2) and 2-px strip at d = 4.0 m (r = 4) over smooth
  //    metric_depth must stay 0% Solid under strictly-disjoint open quadrants.
  {
    Image line_las = Image::Create(64, 64, 1, PixelType::F32, true);
    Image line_md = Image::Create(64, 64, 1, PixelType::F32, true);
    Image line_inv = Image::Create(64, 64, 1, PixelType::U8, true);
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        const bool left_half = (x < 32);
        line_md.At<float>(y, x) = left_half ? 8.0f : 4.0f;
        if (x == 16)
          line_las.At<float>(y, x) = 8.0f;  // 1-px vertical wire at r = 2
        if (x == 48 || x == 49)
          line_las.At<float>(y, x) = 4.0f;  // 2-px vertical pole/strip at r = 4
      }
    }
    const Image line_solid = BuildLasSolidGrid(&line_las, &line_md, line_inv, 320.0);
    Require(CountNonZero(line_solid) == 0,
            "1-px wire (r=2) and 2-px vertical strip (r=4) must stay 0% Solid");
  }

  // 6) geo_invalid=255 suppresses metric-depth bridging while preserving dense LAS las_eroded.
  {
    Image dense_las = Image::Create(32, 32, 1, PixelType::F32, true);
    Image dense_md = Image::Create(32, 32, 1, PixelType::F32, true);
    Image all_inv = Image::Create(32, 32, 1, PixelType::U8, true);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        dense_md.At<float>(y, x) = 2.0f;
        all_inv.At<uint8_t>(y, x) = 255;
        if (x >= 4 && x < 28 && y >= 4 && y < 28)
          dense_las.At<float>(y, x) = 2.0f;
      }
    }
    const Image sparse_blocked = BuildLasSolidGrid(&las, &md, Image::Create(W, H, 1, PixelType::U8, true), 320.0);
    Require(CountNonZero(sparse_blocked) > 0, "Empty-zero geo_invalid allows sparse wall bridging");
    Image all_inv_full = Image::Create(W, H, 1, PixelType::U8, true);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        all_inv_full.At<uint8_t>(y, x) = 255;
    const Image blocked_wall = BuildLasSolidGrid(&las, &md, all_inv_full, 320.0);
    int blocked_a = 0;
    for (int y = 16; y < 48; ++y)
      for (int x = 16; x < 48; ++x)
        if (blocked_wall.At<uint8_t>(y, x) != 0)
          ++blocked_a;
    Require(blocked_a == 0, "geo_invalid=255 must block metric-depth bridging on sparse wall");
    const Image dense_kept = BuildLasSolidGrid(&dense_las, &dense_md, all_inv, 320.0);
    Require(dense_kept.At<uint8_t>(16, 16) == 255,
            "geo_invalid=255 must preserve dense continuous LAS core");
  }

  // 7) Edge cases: nullptr metric_depth, non-positive/infinite focal_px, +inf las_depth, and
  //    fail-fast throws on invalid pixel types or mismatched dimensions.
  {
    const Image no_md = BuildLasSolidGrid(&las, nullptr, inv, 320.0);
    Require(no_md.width == W && no_md.height == H, "nullptr metric_depth must return las_eroded");
    int no_md_a = 0;
    for (int y = 16; y < 48; ++y)
      for (int x = 16; x < 48; ++x)
        if (no_md.At<uint8_t>(y, x) != 0)
          ++no_md_a;
    Require(no_md_a == 0, "Without metric_depth sparse wall must not bridge");

    const Image fallback_f0 = BuildLasSolidGrid(&las, &md, inv, 0.0);
    const Image fallback_inf =
        BuildLasSolidGrid(&las, &md, inv, std::numeric_limits<double>::infinity());
    Require(fallback_f0.At<uint8_t>(32, 32) == 255 && fallback_inf.At<uint8_t>(32, 32) == 255,
            "Zero or infinite focal_px must fall back safely without overflow");

    Image inf_las = Image::Create(32, 32, 1, PixelType::F32, true);
    Image zero_inv = Image::Create(32, 32, 1, PixelType::U8, true);
    for (int y = 0; y < 32; ++y)
      for (int x = 0; x < 32; ++x)
        inf_las.At<float>(y, x) = std::numeric_limits<float>::infinity();
    const Image inf_solid = BuildLasSolidGrid(&inf_las, nullptr, zero_inv, 320.0);
    Require(CountNonZero(inf_solid) == 0, "+inf las_depth must never be treated as continuous");

    auto expect_throw = [](const auto& fn, const char* msg) {
      bool threw = false;
      try {
        (void)fn();
      } catch (const std::runtime_error&) {
        threw = true;
      }
      Require(threw, msg);
    };
    Image bad_type = Image::Create(W, H, 1, PixelType::U8, true);
    Image bad_size = Image::Create(W / 2, H / 2, 1, PixelType::F32, true);
    Image bad_inv = Image::Create(W / 2, H / 2, 1, PixelType::U8, true);
    expect_throw([&] { return BuildLasSolidGrid(&bad_type, &md, inv, 320.0); },
                 "Wrong las_depth pixel type must throw");
    expect_throw([&] { return BuildLasSolidGrid(&las, &bad_type, inv, 320.0); },
                 "Wrong metric_depth pixel type must throw");
    expect_throw([&] { return BuildLasSolidGrid(&las, &md, las, 320.0); },
                 "Wrong geo_invalid pixel type must throw");
    expect_throw([&] { return BuildLasSolidGrid(&las, &bad_size, inv, 320.0); },
                 "Mismatched metric_depth dimensions must throw");
    expect_throw([&] { return BuildLasSolidGrid(&las, &md, bad_inv, 320.0); },
                 "Mismatched geo_invalid dimensions must throw");
  }
}

void TestSupervisionLasSolidPinholeMidRangeAndFullResSkyRim() {
  // 1) Pure-LAS isolated 1-px interior pinholes on a close wall must heal to 100% Solid even when
  //    metric_depth is absent or geo_invalid=255, while L-corners of glass panes stay 0% Solid.
  {
    constexpr int W = 96, H = 96;
    Image las = Image::Create(W, H, 1, PixelType::F32, true);
    Image all_inv = Image::Create(W, H, 1, PixelType::U8, false);
    std::fill(all_inv.bytes.begin(), all_inv.bytes.end(), uint8_t(255));
    // Close solid wall [6..46, 6..46) at d=2.0m with scattered 1-px pinholes every 3 px.
    for (int y = 6; y < 46; ++y) {
      for (int x = 6; x < 46; ++x) {
        if ((x % 3 == 0) && (y % 3 == 0))
          continue;  // 1-px pinhole surrounded by 8 valid neighbors
        las.At<float>(y, x) = 2.0f + 0.002f * float(x - 26);
      }
    }
    // Glass window [16..36, 62..82) inside a 2.0m wall [8..44, 54..90): L-corner (62, 16) has
    // 5 wall neighbors and must never be pinhole-filled or marked Solid.
    for (int y = 8; y < 44; ++y) {
      for (int x = 54; x < 90; ++x) {
        const bool in_glass = (y >= 16 && y < 36 && x >= 62 && x < 82);
        if (!in_glass)
          las.At<float>(y, x) = 2.0f;
      }
    }
    const Image solid_no_md = BuildLasSolidGrid(&las, nullptr, all_inv, 320.0);
    int wall_tot = 0, wall_solid = 0;
    for (int y = 10; y < 42; ++y) {
      for (int x = 10; x < 42; ++x) {
        ++wall_tot;
        if (solid_no_md.At<uint8_t>(y, x) != 0)
          ++wall_solid;
      }
    }
    Require(wall_solid == wall_tot,
            "Isolated 1-px interior LAS pinholes must heal to 100% Solid without metric_depth");
    int glass_solid = 0;
    for (int y = 16; y < 36; ++y)
      for (int x = 61; x < 82; ++x)
        if (solid_no_md.At<uint8_t>(y, x) != 0)
          ++glass_solid;
    Require(glass_solid == 0,
            "Glass pane, L-corner, and wall-to-glass border x=61 must remain 0% Solid");
  }

  // 2) Mid-range narrow concrete pillar (d=8.0m >= 0.015*320=4.8m, 7-grid-px wide) preserves
  //    5/7 width Solid (1-grid-px margin), while 1-px wire and 2-px strip at d=8.0m stay 0% Solid.
  {
    constexpr int W = 80, H = 64;
    Image las = Image::Create(W, H, 1, PixelType::F32, true);
    Image zero_inv = Image::Create(W, H, 1, PixelType::U8, true);
    for (int y = 8; y < 56; ++y) {
      for (int x = 16; x < 23; ++x)
        las.At<float>(y, x) = 8.0f;  // 7-grid-px concrete pillar
      las.At<float>(y, 44) = 8.0f;   // 1-px wire
      las.At<float>(y, 56) = 8.0f;   // 2-px strip
      las.At<float>(y, 57) = 8.0f;
    }
    const Image solid = BuildLasSolidGrid(&las, nullptr, zero_inv, 320.0);
    int pillar_solid = 0;
    for (int x = 16; x < 23; ++x)
      if (solid.At<uint8_t>(32, x) != 0)
        ++pillar_solid;
    Require(pillar_solid == 5,
            "7-grid-px mid-range concrete pillar at d=8m must preserve 5/7 grid width Solid");
    int wire_solid = 0;
    for (int y = 8; y < 56; ++y)
      for (int x = 35; x < 70; ++x)
        if (solid.At<uint8_t>(y, x) != 0)
          ++wire_solid;
    Require(wire_solid == 0, "1-px wire and 2-px strip at d=8m must remain 0% Solid");
  }

  // 2b) Parallel 1-px wires (d=8m) and parallel 2-px struts (d=2m) separated by a 1-px empty air
  //     slit must stay 0% Solid (air slit must never cascade through las_filled into las_cont).
  {
    constexpr int W = 80, H = 64;
    Image las = Image::Create(W, H, 1, PixelType::F32, true);
    Image zero_inv = Image::Create(W, H, 1, PixelType::U8, true);
    for (int y = 8; y < 56; ++y) {
      // Twin 1-px wires at x=12, 14 with 1-px air slit at x=13 (d=8m >= close_overhang_d)
      las.At<float>(y, 12) = 8.0f;
      las.At<float>(y, 14) = 8.0f;
      // Twin 2-px struts at x=40,41 and x=43,44 with 1-px air slit at x=42 (d=2m < close_overhang_d)
      las.At<float>(y, 40) = 2.0f;
      las.At<float>(y, 41) = 2.0f;
      las.At<float>(y, 43) = 2.0f;
      las.At<float>(y, 44) = 2.0f;
    }
    const Image solid = BuildLasSolidGrid(&las, nullptr, zero_inv, 320.0);
    Require(CountNonZero(solid) == 0,
            "1-px air slits between parallel 1-px wires or 2-px struts must remain 0% Solid");
  }

  // 3) Single-scale monocular drift (~19% scale offset) still bridges sparse close wall via
  //    4-quadrant enclosure, while 3.0m behind-glass LAS over 2.0m md (50% offset) stays 0% Solid.
  {
    constexpr int W = 128, H = 64;
    Image las = Image::Create(W, H, 1, PixelType::F32, true);
    Image md = Image::Create(W, H, 1, PixelType::F32, true);
    Image zero_inv = Image::Create(W, H, 1, PixelType::U8, true);
    for (int y = 8; y < 56; ++y) {
      for (int x = 8; x < 56; ++x) {
        md.At<float>(y, x) = 1.68f;  // |2.0 - 1.68| / 1.68 = 19% <= 25%
        if ((x % 2 == 0) && (y % 2 == 0))
          las.At<float>(y, x) = 2.0f;
      }
      for (int x = 72; x < 120; ++x) {
        md.At<float>(y, x) = 2.0f;
        const bool in_glass = (y >= 18 && y < 46 && x >= 82 && x < 110);
        if (!in_glass)
          las.At<float>(y, x) = 2.0f;
        else if ((x % 2 == 0) && (y % 2 == 0))
          las.At<float>(y, x) = 3.0f;  // 50% behind-glass return > 25% tolerance
      }
    }
    const Image solid = BuildLasSolidGrid(&las, &md, zero_inv, 320.0);
    int drift_tot = 0, drift_solid = 0;
    for (int y = 16; y < 48; ++y) {
      for (int x = 16; x < 48; ++x) {
        ++drift_tot;
        if (solid.At<uint8_t>(y, x) != 0)
          ++drift_solid;
      }
    }
    Require(drift_solid * 20 >= drift_tot * 19,
            "19% single-scale monocular drift on sparse close wall must bridge >= 95% Solid");
    int glass_solid = 0;
    for (int y = 18; y < 46; ++y)
      for (int x = 81; x < 110; ++x)
        if (solid.At<uint8_t>(y, x) != 0)
          ++glass_solid;
    Require(glass_solid == 0, "Behind-glass 3.0m LAS over 2.0m md must remain 0% Solid");
  }

  // 4) BuildFullResSkyRimMask produces exact Chebyshev-radius rim and empty on no-sky masks.
  {
    Image full = Image::Create(64, 64, 1, PixelType::U8, false);
    std::fill(full.bytes.begin(), full.bytes.end(), uint8_t(255));
    Require(BuildFullResSkyRimMask(full, 3).Empty(), "No-sky mask must return empty rim");
    for (int y = 16; y < 26; ++y)
      for (int x = 20; x < 30; ++x)
        full.At<uint8_t>(y, x) = 128;
    const Image rim = BuildFullResSkyRimMask(full, 3);
    Require(rim.width == 64 && rim.height == 64, "Sky rim dimensions must match input");
    int inside = 0, outside = 0;
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        const bool expected = (y >= 13 && y < 29 && x >= 17 && x < 33);
        const bool got = rim.At<uint8_t>(y, x) != 0;
        if (expected) {
          Require(got, "Pixel within Chebyshev radius 3 of sky must be marked in rim");
          ++inside;
        } else {
          Require(!got, "Pixel beyond Chebyshev radius 3 of sky must stay outside rim");
          ++outside;
        }
      }
    }
    Require(inside == 16 * 16 && outside == 64 * 64 - 16 * 16, "Exact rim pixel count mismatch");
    // INT_MAX radius must clamp safely without signed overflow and cover entire image.
    const Image rim_max = BuildFullResSkyRimMask(full, std::numeric_limits<int>::max());
    Require(CountNonZero(rim_max) == 64 * 64, "INT_MAX sky rim radius must clamp safely");
    bool threw = false;
    try {
      Image bad = Image::Create(16, 16, 1, PixelType::F32, true);
      (void)BuildFullResSkyRimMask(bad, 2);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "BuildFullResSkyRimMask must throw on non-U8 pixel type");
  }
}

void TestLasPlyParallelAndInMemoryRecolorParity() {
  TempDirGuard tmp("las_ply_recolor_parity");
  const Eigen::Vector3d origin(10.0, -5.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& world) -> std::array<int32_t, 3> {
    return {static_cast<int32_t>(std::llround((world.x() - origin.x()) / scale.x())),
            static_cast<int32_t>(std::llround((world.y() - origin.y()) / scale.y())),
            static_cast<int32_t>(std::llround((world.z() - origin.z()) / scale.z()))};
  };

  std::vector<LasPoint> records;
  records.reserve(2000);
  for (int i = 0; i < 1800; ++i) {
    LasPoint p{};
    const double wx = -1.2 + 0.08 * (i % 30);
    const double wy = -0.9 + 0.09 * ((i / 30) % 20);
    const double wz = 4.5 + 0.5 * (i % 11);
    p.raw = to_raw(Eigen::Vector3d(wx, wy, wz));
    p.classification = 2;
    p.rgb = {static_cast<uint16_t>((1000 + i * 37) & 0xFFFF),
             static_cast<uint16_t>((40000 - i * 19) & 0xFFFF),
             static_cast<uint16_t>((5000 + i * 29) & 0xFFFF)};
    records.push_back(p);
  }
  for (int i = 0; i < 200; ++i) {
    LasPoint noise{};
    noise.raw = to_raw(Eigen::Vector3d(0.05 * i, 0.0, 6.0));
    noise.classification = (i % 2 == 0) ? 7 : 128;
    noise.rgb = {65535, 0, 0};
    records.push_back(noise);
  }

  const fs::path las_path = tmp.path / "scene.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(4);
  const std::array<double, 4> x_offsets{-0.15, -0.05, 0.05, 0.15};
  for (uint32_t i = 0; i < 4; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(x_offsets[i], 0.0, 0.0));
  }

  const fs::path ply_seq = tmp.path / "seq.ply";
  const fs::path ply_par = tmp.path / "par.ply";
  const fs::path ply_par_mem = tmp.path / "par_mem.ply";
  const fs::path ply_buf_out = tmp.path / "buf.ply";
  const Json rep_seq =
      ExportLasPly(las_path, header, ply_seq, 0.25, &model, {}, {}, nullptr, 1, nullptr);
  const Json rep_par =
      ExportLasPly(las_path, header, ply_par, 0.25, &model, {}, {}, nullptr, 4, nullptr);
  std::vector<uint8_t> mem_buf;
  const Json rep_mem =
      ExportLasPly(las_path, header, ply_par_mem, 0.25, &model, {}, {}, nullptr, 4, &mem_buf);
  const uint64_t n_seq = rep_seq.at("points").get<uint64_t>();
  const uint64_t n_par = rep_par.at("points").get<uint64_t>();
  const uint64_t n_mem = rep_mem.at("points").get<uint64_t>();
  Require(n_seq > 0 && n_seq == n_par && n_seq == n_mem,
          "Sequential vs parallel ExportLasPly vertex count mismatch");
  Require(!fs::exists(ply_par_mem),
          "ExportLasPly with out_vertices_buf must skip redundant intermediate disk write");
  Require(mem_buf.size() == static_cast<size_t>(n_mem) * 27u,
          "ExportLasPly in-memory vertex buffer size mismatch");

  auto read_ply_payload = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read PLY output");
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line == "end_header")
        break;
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  const std::vector<uint8_t> seq_bytes = read_ply_payload(ply_seq);
  const std::vector<uint8_t> par_bytes = read_ply_payload(ply_par);
  Require(seq_bytes == par_bytes && seq_bytes == mem_buf,
          "Parallel ExportLasPly / mem_buf payload must be bit-identical to sequential output");

  std::array<PhotometricCamGrid, 2> grids{};
  for (int c = 0; c < 2; ++c) {
    grids[c].width = 32;
    grids[c].height = 32;
    grids[c].scale_x = double(grids[c].width) / double(model.cameras[c].width);
    grids[c].scale_y = double(grids[c].height) / double(model.cameras[c].height);
  }
  std::vector<DiffuseViewRecord> views;
  for (uint32_t i = 0; i < 4; ++i) {
    DiffuseViewRecord rec;
    rec.image_id = i;
    rec.camera_id = 0;
    rec.depth = Image::Create(32, 32, 1, PixelType::F32, false);
    rec.diffuse_weight = Image::Create(32, 32, 1, PixelType::U8, false);
    rec.srgb_cal = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        rec.depth.At<float>(y, x) = 5.0f;
        rec.diffuse_weight.At<uint8_t>(y, x) = 255;
        uint8_t* rgb = &rec.srgb_cal.At<uint8_t>(y, x, 0);
        rgb[0] = 35;
        rgb[1] = 175;
        rgb[2] = 65;
      }
    }
    views.push_back(std::move(rec));
  }
  const fs::path views_path = tmp.path / "diffuse_views.bin";
  WriteDiffuseViewsArchive(views_path, grids, views);

  const Json rec_file = RecolorPlyDiffuse(ply_seq, model, nullptr, views_path, 2);
  const Json rec_mem =
      RecolorPlyDiffuseBuffer(mem_buf, n_par, ply_buf_out, model, nullptr, views_path, 2);
  Require(rec_file.at("recolored_points").get<uint64_t>() > 0 &&
              rec_file.at("recolored_points").get<uint64_t>() ==
                  rec_mem.at("recolored_points").get<uint64_t>(),
          "In-memory RecolorPlyDiffuseBuffer count mismatch against file path");
  Require(read_ply_payload(ply_seq) == read_ply_payload(ply_buf_out),
          "RecolorPlyDiffuseBuffer output PLY must match RecolorPlyDiffuse byte-for-byte");
}

void TestSupervisionGpuFp32ProjectNearestParity() {
  using namespace supervision_gpu;
  ComputeStream stream;
  const int w = 64, h = 64;
  Camera cam;
  cam.width = w;
  cam.height = h;
  cam.params = {32.0, 32.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<Vec3f> host_rays(static_cast<size_t>(w * h));
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const Eigen::Vector3d ray = cam.Ray(Eigen::Vector2d(double(x) + 0.5, double(y) + 0.5));
      host_rays[static_cast<size_t>(y * w + x)] =
          Vec3f{float(ray.x()), float(ray.y()), float(ray.z())};
    }
  }

  const int32_t rx = 1000000, ry = -500000, rz = 200000;
  std::vector<Surfel> surfels;
  const unsigned normal_world_z = (32768u << 16) | 32768u;
  surfels.push_back(Surfel{Vec3i{rx, ry, rz + 12500}, normal_world_z, 0.0f});
  surfels.push_back(Surfel{Vec3i{rx + 2500, ry - 1500, rz + 10000}, normal_world_z, 0.03f});

  Projection proj{};
  proj.rotation[0] = 1.f;
  proj.rotation[4] = 1.f;
  proj.rotation[8] = 1.f;
  for (int k = 0; k < 8; ++k)
    proj.params[k] = float(cam.params[k]);
  proj.scales[0] = proj.scales[1] = proj.scales[2] = 0.001f;
  proj.ref_raw[0] = rx;
  proj.ref_raw[1] = ry;
  proj.ref_raw[2] = rz;
  proj.max_q2 = float(MaxDepth * MaxDepth);

  DeviceBuffer d_pts(surfels.size() * sizeof(Surfel));
  DeviceBuffer d_cam(sizeof(Projection));
  DeviceBuffer d_rays(host_rays.size() * sizeof(Vec3f));
  DeviceBuffer d_nearest(static_cast<size_t>(w * h) * sizeof(float));
  DeviceBuffer d_packed(static_cast<size_t>(w * h) * sizeof(uint64_t));
  std::vector<float> init_nearest(static_cast<size_t>(w * h),
                                  std::numeric_limits<float>::infinity());
  std::vector<uint64_t> init_packed(static_cast<size_t>(w * h), ~0ull);
  CopyH2D(d_pts.data, surfels.data(), d_pts.bytes);
  CopyH2D(d_cam.data, &proj, d_cam.bytes);
  CopyH2D(d_rays.data, host_rays.data(), d_rays.bytes);
  CopyH2D(d_nearest.data, init_nearest.data(), d_nearest.bytes);
  CopyH2D(d_packed.data, init_packed.data(), d_packed.bytes);

  ProjectNearest(static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
                 static_cast<const Projection*>(d_cam.data),
                 static_cast<const Vec3f*>(d_rays.data), static_cast<float*>(d_nearest.data), w, h,
                 stream.Handle());
  ProjectNearestWithNormals(
      static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
      static_cast<const Projection*>(d_cam.data), static_cast<const Vec3f*>(d_rays.data),
      static_cast<uint64_t*>(d_packed.data), w, h, stream.Handle());
  stream.Synchronize();

  std::vector<float> out_d(static_cast<size_t>(w * h));
  std::vector<uint64_t> out_p(static_cast<size_t>(w * h));
  CopyD2HAsync(out_d.data(), d_nearest.data, d_nearest.bytes, stream.Handle());
  CopyD2HAsync(out_p.data(), d_packed.data, d_packed.bytes, stream.Handle());
  stream.Synchronize();

  const float center_d = out_d[static_cast<size_t>(32 * w + 32)];
  RequireNearScalar(center_d, 12.5, 1e-3, "FP32 camera-relative ProjectNearest depth mismatch");
  const uint64_t pk = out_p[static_cast<size_t>(32 * w + 32)];
  const uint32_t pk_bits = static_cast<uint32_t>(pk >> 32);
  float packed_d = 0.f;
  std::memcpy(&packed_d, &pk_bits, sizeof(float));
  RequireNearScalar(packed_d, 12.5, 1e-3, "ProjectNearestWithNormals packed depth mismatch");
}

void TestSupervisionGpuDedupVoxelCentroids() {
  using namespace supervision_gpu;
  ComputeStream stream;
  const Vec3i origin{10000, -5000, 2000};
  const Vec3f scale{0.001f, 0.001f, 0.001f};
  std::vector<Vec3i> pts{
      Vec3i{origin.x + 0, origin.y + 0, origin.z + 0},
      Vec3i{origin.x + 2, origin.y + 4, origin.z + 6},
      Vec3i{origin.x + 15, origin.y + 21, origin.z + 33},
      Vec3i{origin.x + 16, origin.y + 22, origin.z + 34},
      Vec3i{origin.x + 17, origin.y + 23, origin.z + 35},
      Vec3i{origin.x + 100, origin.y + 0, origin.z + 0},
      Vec3i{origin.x + 104, origin.y + 2, origin.z + 6},
      Vec3i{origin.x + 53, origin.y + 57, origin.z + 59},
      Vec3i{origin.x + 81, origin.y + 13, origin.z + 27},
  };

  std::vector<Vec3i> out = DedupVoxelCentroids(pts, origin, scale, 0.01f, stream.Handle());
  Require(out.size() == 5, "DedupVoxelCentroids should merge 9 points into 5 unique voxels");
  auto cmp = [](const Vec3i& a, const Vec3i& b) {
    return std::tie(a.x, a.y, a.z) < std::tie(b.x, b.y, b.z);
  };
  std::sort(out.begin(), out.end(), cmp);
  std::vector<Vec3i> expected{
      Vec3i{origin.x + 1, origin.y + 2, origin.z + 3},
      Vec3i{origin.x + 16, origin.y + 22, origin.z + 34},
      Vec3i{origin.x + 53, origin.y + 57, origin.z + 59},
      Vec3i{origin.x + 81, origin.y + 13, origin.z + 27},
      Vec3i{origin.x + 102, origin.y + 1, origin.z + 3},
  };
  std::sort(expected.begin(), expected.end(), cmp);
  for (size_t i = 0; i < expected.size(); ++i) {
    Require(out[i].x == expected[i].x && out[i].y == expected[i].y && out[i].z == expected[i].z,
            "DedupVoxelCentroids centroid mismatch at index " + std::to_string(i));
  }
}

void TestCacheReadFeatureRetrievalParityAndErrors() {
  const fs::path tmp_dir =
      fs::temp_directory_path() / "geosunpre_test_read_feature_retrieval";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir);

  auto make_features = [](uint32_t img_id, size_t n) {
    FeatureSet fs_out;
    fs_out.image = img_id;
    fs_out.dimension = 256;
    fs_out.pixels.resize(n);
    fs_out.normalized.resize(n);
    fs_out.scores.resize(n);
    fs_out.descriptors.resize(n * 256);
    fs_out.colors.resize(n);
    for (size_t i = 0; i < n; ++i) {
      fs_out.pixels[i] = {float(i) * 1.25f + 10.f, float(i) * 0.75f + 20.f};
      fs_out.normalized[i] = {float(i) / float(n) - 0.5f, 0.5f - float(i) / float(n)};
      fs_out.scores[i] = 0.01f * float(i + 1);
      fs_out.colors[i] = {uint8_t(i & 255), uint8_t((i * 3) & 255), uint8_t((i * 7) & 255)};
      for (size_t d = 0; d < 256; ++d)
        fs_out.descriptors[i * 256 + d] = std::sin(float(i * 13 + d * 7 + img_id));
    }
    for (size_t d = 0; d < 256; ++d)
      fs_out.retrieval[d] = std::cos(float(d * 11 + img_id * 5)) * 0.0625f;
    return fs_out;
  };

  // Edge case: minimum N=32 and normal N=257
  for (const auto [img_id, n] : std::vector<std::pair<uint32_t, size_t>>{{0u, 32u}, {7u, 257u}}) {
    const fs::path p = tmp_dir / ("feat_" + std::to_string(img_id) + ".bin");
    const FeatureSet expected = make_features(img_id, n);
    WriteFeatures(p, expected);
    const FeatureSet full = ReadFeatures(p);
    const std::array<float, 256> fast = ReadFeatureRetrieval(p);
    Require(full.retrieval == expected.retrieval, "ReadFeatures retrieval mismatch");
    Require(std::memcmp(fast.data(), full.retrieval.data(), sizeof(fast)) == 0,
            "ReadFeatureRetrieval bit-parity mismatch for N=" + std::to_string(n));
  }

  // Error path 1: truncated file
  {
    const fs::path p = tmp_dir / "truncated.bin";
    WriteFeatures(p, make_features(1, 32));
    const auto sz = fs::file_size(p);
    fs::resize_file(p, sz - 4);
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(p);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on truncated feature file");
  }

  // Error path 2: trailing extra byte
  {
    const fs::path p = tmp_dir / "trailing.bin";
    WriteFeatures(p, make_features(2, 32));
    {
      std::ofstream out(p, std::ios::binary | std::ios::app);
      const char extra = 0x42;
      out.write(&extra, 1);
    }
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(p);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on trailing extra bytes");
  }

  // Error path 3: bad magic header
  {
    const fs::path p = tmp_dir / "bad_magic.bin";
    WriteFeatures(p, make_features(3, 32));
    {
      std::fstream io(p, std::ios::binary | std::ios::in | std::ios::out);
      io.seekp(8);
      const char bad = 'X';
      io.write(&bad, 1);
    }
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(p);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on bad magic header");
  }

  // Error path 4: missing file
  {
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(tmp_dir / "does_not_exist.bin");
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on missing file");
  }

  fs::remove_all(tmp_dir, ec);
}

void TestCoreImageOpsBoxFilterReferenceParityAndEdgeCases() {
  auto map_idx = [](int i, int n, BorderMode mode) -> int {
    if (i >= 0 && i < n)
      return i;
    if (mode == BorderMode::Constant)
      return -1;
    if (mode == BorderMode::Replicate)
      return std::clamp(i, 0, n - 1);
    if (n <= 1)
      return 0;
    const int p = 2 * (n - 1);
    i %= p;
    if (i < 0)
      i += p;
    return i < n ? i : p - i;
  };
  auto ref_box = [&](ImageView src, int kw, int kh, bool normalize, BorderMode mode) {
    std::vector<double> out(size_t(src.width) * size_t(src.height), 0.0);
    const int rx = kw / 2, ry = kh / 2;
    const double inv = normalize ? 1.0 / (double(kw) * double(kh)) : 1.0;
    auto read_px = [&](int y, int x) -> double {
      if (y < 0 || x < 0)
        return 0.0;
      if (src.type == PixelType::U8)
        return double(src.Row<uint8_t>(y)[x]);
      if (src.type == PixelType::F32)
        return double(src.Row<float>(y)[x]);
      return src.Row<double>(y)[x];
    };
    for (int y = 0; y < src.height; ++y) {
      for (int x = 0; x < src.width; ++x) {
        double sum = 0.0;
        for (int dy = -ry; dy <= ry; ++dy) {
          const int sy = map_idx(y + dy, src.height, mode);
          for (int dx = -rx; dx <= rx; ++dx) {
            const int sx = map_idx(x + dx, src.width, mode);
            sum += read_px(sy, sx);
          }
        }
        out[size_t(y) * size_t(src.width) + size_t(x)] = sum * inv;
      }
    }
    return out;
  };

  std::mt19937 rng(20261214);
  std::uniform_real_distribution<double> u01(-5.0, 17.0);
  const std::vector<std::tuple<int, int, int, int>> shapes = {
      {1, 1, 1, 1},
      {1, 1, 5, 5},      // kw > w and kh > h
      {3, 5, 9, 11},     // kw > w and kh > h
      {17, 19, 3, 5},    // small odd
      {17, 19, 17, 19},  // kw == w, kh == h
      {73, 41, 15, 21},  // wide interior + borders
      {64, 37, 33, 1},   // 1D horizontal
      {37, 64, 1, 33},   // 1D vertical
  };
  const std::vector<BorderMode> modes = {
      BorderMode::Reflect101, BorderMode::Constant, BorderMode::Replicate};

  for (const auto& [w, h, kw, kh] : shapes) {
    Image img_u8 = Image::Create(w, h, 1, PixelType::U8);
    Image img_f32 = Image::Create(w, h, 1, PixelType::F32);
    Image img_f64 = Image::Create(w, h, 1, PixelType::F64);
    for (int y = 0; y < h; ++y) {
      uint8_t* ru = img_u8.Row<uint8_t>(y);
      float* rf = img_f32.Row<float>(y);
      double* rd = img_f64.Row<double>(y);
      for (int x = 0; x < w; ++x) {
        ru[x] = uint8_t((x * 37 + y * 91 + 13) & 255);
        const double v = u01(rng);
        rf[x] = float(v);
        rd[x] = v;
      }
    }
    for (const BorderMode mode : modes) {
      for (const bool norm : {true, false}) {
        const auto check_f32 = [&](ImageView src, const char* tag) {
          const Image got = BoxFilterF32(src, kw, kh, norm, mode);
          const auto exp = ref_box(src, kw, kh, norm, mode);
          for (int y = 0; y < h; ++y) {
            const float* row = got.Row<float>(y);
            for (int x = 0; x < w; ++x) {
              const double e = exp[size_t(y) * size_t(w) + size_t(x)];
              const double tol = 1e-4 * std::max(1.0, std::abs(e));
              RequireNearScalar(double(row[x]), e, tol,
                                std::string("BoxFilterF32 parity mismatch ") + tag);
            }
          }
        };
        check_f32(img_u8.View(), "U8");
        check_f32(img_f32.View(), "F32");
        check_f32(img_f64.View(), "F64");

        const Image got64 = BoxFilterF64(img_f64.View(), kw, kh, norm, mode);
        const auto exp64 = ref_box(img_f64.View(), kw, kh, norm, mode);
        for (int y = 0; y < h; ++y) {
          const double* row = got64.Row<double>(y);
          for (int x = 0; x < w; ++x) {
            const double e = exp64[size_t(y) * size_t(w) + size_t(x)];
            const double tol = 1e-11 * std::max(1.0, std::abs(e));
            RequireNearScalar(row[x], e, tol, "BoxFilterF64 parity mismatch");
          }
        }
      }
    }
  }
}

void TestModelFilterSubsetMatchesFullFilter() {
  const Camera cam = MakeFisheyeCamera(0);
  Reconstruction base;
  base.cameras = {cam, cam};
  base.images.resize(5);
  const std::array<Eigen::Vector3d, 5> centers = {
      Eigen::Vector3d(0.0, 0.0, 0.0),
      Eigen::Vector3d(1.5, 0.0, 0.0),
      Eigen::Vector3d(3.0, 0.0, 0.0),
      Eigen::Vector3d(4.5, 0.0, 0.0),
      Eigen::Vector3d(6.0, 0.0, 0.0),
  };
  for (uint32_t i = 0; i < 5; ++i) {
    base.images[i].camera = 0;
    base.images[i].registered = (i < 4);  // image 4 is unregistered
    base.images[i].pose.Set(Eigen::Quaterniond::Identity(), -centers[i]);
  }

  auto add_pt = [&](const Eigen::Vector3d& xyz,
                    const std::vector<std::pair<uint32_t, Eigen::Vector2d>>& obs_offsets) {
    ModelPoint pt;
    pt.xyz = xyz;
    for (const auto& [img, off] : obs_offsets) {
      const Eigen::Vector2d px = cam.Project(base.images[img].pose.Apply(xyz)) + off;
      const uint32_t f = uint32_t(base.images[img].pixels.size());
      base.images[img].pixels.push_back(px);
      base.images[img].points.push_back(NoPoint);
      pt.track.push_back({img, f});
    }
    base.points.push_back(std::move(pt));
  };

  // Point 0: good 3-view point across images 0, 1, 2
  add_pt({1.5, 0.2, 6.0}, {{0, {0.1, -0.1}}, {1, {0.0, 0.2}}, {2, {-0.1, 0.0}}});
  // Point 1: 3-view point with outlier in image 1 (inside subset {0,1}), should trim obs 1 and keep {0,2}
  add_pt({1.5, -0.4, 6.5}, {{0, {0.0, 0.0}}, {1, {25.0, 0.0}}, {2, {0.1, 0.0}}});
  // Point 2: 2-view point across {1, 3} with outlier in image 1 -> track drops to 1 -> must be fully erased, including ref in image 3!
  add_pt({3.0, 0.5, 7.0}, {{1, {30.0, 0.0}}, {3, {0.0, 0.0}}});
  // Point 3: low-parallax far point across {0, 1} -> must be erased by subset {0,1}
  add_pt({0.75, 0.0, 400.0}, {{0, {0.0, 0.0}}, {1, {0.0, 0.0}}});
  // Point 4: outlier point purely outside subset {0,1}, living on {2, 3}
  add_pt({3.75, 0.1, 6.0}, {{2, {20.0, 0.0}}, {3, {0.0, 0.0}}});
  // Point 5: 3-view point across {0, 2, 3} with observation in image 0 behind camera (z < 0),
  // wait: let's add a point at z = -2 behind image 0's local frame? Better: image 0 looks +Z,
  // place point 5 at (2.0, -0.2, 5.5) with good obs on {0, 2, 3} and check a second subset containing unregistered image 4 in subset_images is safely ignored.
  add_pt({2.0, -0.2, 5.5}, {{0, {0.0, 0.0}}, {2, {0.0, 0.0}}, {3, {0.0, 0.0}}});
  base.RebuildReferences();

  // Case 1: empty subset or unregistered-only subset is a no-op
  {
    Reconstruction m = base;
    m.FilterSubset({}, 6.0, 0.5);
    m.FilterSubset({4}, 6.0, 0.5);
    Require(m.Observations() == base.Observations(), "Empty/unregistered FilterSubset should not modify observations");
  }

  // Case 2: partial subset {0, 1} cleans points 1, 2, 3 while leaving point 4 untouched,
  // and cleans image 3's point reference to erased point 2!
  {
    Reconstruction m = base;
    m.FilterSubset({0, 1, 4}, 6.0, 0.5);
    Require(m.points[0].track.size() == 3, "Point 0 should retain all 3 observations");
    Require(m.points[1].track.size() == 2, "Point 1 should drop outlier in image 1");
    Require(m.points[2].track.empty(), "Point 2 should be erased when track drops below 2");
    Require(m.points[3].track.empty(), "Point 3 should be erased for low parallax");
    Require(m.points[4].track.size() == 2, "Point 4 outside subset should remain untouched");
    Require(m.points[5].track.size() == 3, "Point 5 valid track should remain intact");
    // Verify image references strictly match RebuildReferences()
    Reconstruction verify = m;
    verify.RebuildReferences();
    for (uint32_t i = 0; i < 5; ++i)
      Require(m.images[i].points == verify.images[i].points,
              "FilterSubset left inconsistent image.points refs on image " + std::to_string(i));
  }

  // Case 3: full registered subset {0, 1, 2, 3} must be bit-exact identical to Filter()
  {
    Reconstruction m_full = base;
    Reconstruction m_sub = base;
    m_full.Filter(6.0, 0.5, 1);
    m_sub.FilterSubset({0, 1, 2, 3}, 6.0, 0.5);
    Require(m_full.points.size() == m_sub.points.size(), "Point array size mismatch");
    for (size_t p = 0; p < m_full.points.size(); ++p) {
      Require(m_full.points[p].track.size() == m_sub.points[p].track.size(),
              "Track size mismatch at point " + std::to_string(p));
      for (size_t k = 0; k < m_full.points[p].track.size(); ++k) {
        Require(m_full.points[p].track[k].image == m_sub.points[p].track[k].image &&
                    m_full.points[p].track[k].feature == m_sub.points[p].track[k].feature,
                "Track observation mismatch at point " + std::to_string(p));
      }
      RequireNearScalar(m_full.points[p].error, m_sub.points[p].error, 1e-12,
                        "Point error mismatch at point " + std::to_string(p));
    }
    for (uint32_t i = 0; i < 5; ++i)
      Require(m_full.images[i].points == m_sub.images[i].points,
              "Full-subset FilterSubset refs mismatch on image " + std::to_string(i));
  }
}

void TestOptimizationLocalVariableImagesFastPointLookup() {
  const Camera cam = MakeFisheyeCamera(0);
  Reconstruction model;
  model.cameras = {cam, cam};
  const uint32_t n_images = 6;
  model.images.resize(n_images);
  std::vector<Eigen::Vector3d> nav(n_images);
  for (uint32_t i = 0; i < n_images; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    const Eigen::Vector3d c(double(i) * 1.2, 0.1 * double(i % 2), 0.0);
    nav[i] = c;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c);
  }
  std::mt19937 rng(777);
  std::uniform_real_distribution<double> ux(-2.0, 8.0), uy(-2.0, 2.0), uz(4.0, 9.0);
  for (int k = 0; k < 60; ++k) {
    ModelPoint pt;
    pt.xyz = {ux(rng), uy(rng), uz(rng)};
    for (uint32_t i = 0; i < n_images; ++i) {
      const Eigen::Vector3d v = model.images[i].pose.Apply(pt.xyz);
      if (v.z() <= 1.0)
        continue;
      const uint32_t f = uint32_t(model.images[i].pixels.size());
      model.images[i].pixels.push_back(cam.Project(v));
      model.images[i].points.push_back(NoPoint);
      pt.track.push_back({i, f});
    }
    if (pt.track.size() >= 2)
      model.points.push_back(std::move(pt));
  }
  // Perturb pose of image 2 and point 0, then run local BA with variable_images = {2}
  const Eigen::Vector3d gt_center2 = model.images[2].pose.Center();
  model.images[2].pose.Set(
      Eigen::Quaterniond(Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitY())),
      -(Eigen::Quaterniond(Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitY())) *
        (gt_center2 + Eigen::Vector3d(0.05, -0.04, 0.03))));
  model.RebuildReferences();

  const std::array<Camera, 2> initial = model.cameras;
  OptimizationOptions opt_local;
  opt_local.workers = 2;
  opt_local.iterations = 30;
  opt_local.variable_images = {2};
  opt_local.navigation = nav;
  const Json report = Optimize(model, initial, "fixed", opt_local);
  Require(report.at("observations").get<size_t>() > 0, "Local BA should include observations");
  RequireNear(model.images[2].pose.Center(), gt_center2, 1e-2,
              "Local BA with fast point lookup should recover perturbed camera center");

  // Out-of-bounds selected_points and stale out-of-bounds image.points refs must be safely skipped
  {
    Reconstruction m_oob = model;
    std::set<uint64_t> sel;
    for (uint64_t pid = 0; pid < std::min<uint64_t>(10, m_oob.points.size()); ++pid)
      sel.insert(pid);
    sel.insert(m_oob.points.size() + 999);
    OptimizationOptions opt_sel = opt_local;
    opt_sel.iterations = 10;
    opt_sel.selected_points = sel;
    const Json rep_sel = Optimize(m_oob, initial, "fixed", opt_sel);
    Require(rep_sel.at("observations").get<size_t>() > 0,
            "selected_points with out-of-bounds pid should skip invalid pid safely");

    Reconstruction m_stale = model;
    m_stale.images[2].pixels.push_back(Eigen::Vector2d(100.0, 100.0));
    m_stale.images[2].points.push_back(m_stale.points.size() + 77);
    OptimizationOptions opt_stale = opt_local;
    opt_stale.iterations = 10;
    const Json rep_stale = Optimize(m_stale, initial, "fixed", opt_stale);
    Require(rep_stale.at("observations").get<size_t>() > 0,
            "variable_images fast lookup should ignore out-of-bounds stale pid safely");
  }
}

void TestSupervisionGpuTiledMultiCameraParity() {
  using namespace supervision_gpu;
  ComputeStream stream;
  const int w = 32, h = 32;
  Camera cam;
  cam.width = w;
  cam.height = h;
  cam.params = {16.0, 16.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<Vec3f> host_rays(static_cast<size_t>(w * h));
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const Eigen::Vector3d ray = cam.Ray(Eigen::Vector2d(double(x) + 0.5, double(y) + 0.5));
      host_rays[static_cast<size_t>(y * w + x)] =
          Vec3f{float(ray.x()), float(ray.y()), float(ray.z())};
    }

  const size_t n_cams = 37;  // > kProjectCamTile (32) to test full tile + partial tail tile
  std::vector<Projection> cams(n_cams);
  std::vector<Surfel> surfels;
  const unsigned normal_z = (32768u << 16) | 32768u;
  for (size_t c = 0; c < n_cams; ++c) {
    Projection p{};
    p.rotation[0] = 1.f;
    p.rotation[4] = 1.f;
    p.rotation[8] = 1.f;
    for (int k = 0; k < 8; ++k)
      p.params[k] = float(cam.params[k]);
    p.scales[0] = p.scales[1] = p.scales[2] = 0.001f;
    // Spread cameras along X by 4 m each (total 144 m > MaxDepth = 65.535 m) so tile AABB culls far surfels
    p.ref_raw[0] = int32_t(c * 4000);
    p.ref_raw[1] = -2000;
    p.ref_raw[2] = 1000;
    p.max_q2 = float(MaxDepth * MaxDepth);
    cams[c] = p;
    // Add in-front surfel with normal+radius, behind-camera surfel, and far surfel
    surfels.push_back(Surfel{Vec3i{p.ref_raw[0], p.ref_raw[1], p.ref_raw[2] + 5000 + int32_t(c * 100)},
                             normal_z, 0.04f});
    surfels.push_back(Surfel{Vec3i{p.ref_raw[0] + 500, p.ref_raw[1] - 300, p.ref_raw[2] + 8000},
                             0u, 0.0f});
    surfels.push_back(Surfel{Vec3i{p.ref_raw[0], p.ref_raw[1], p.ref_raw[2] - 4000},
                             normal_z, 0.03f});
  }
  // Very far surfel outside every tile AABB
  surfels.push_back(Surfel{Vec3i{900000, 900000, 900000}, normal_z, 0.05f});

  const size_t img_px = size_t(w * h);
  DeviceBuffer d_pts(surfels.size() * sizeof(Surfel));
  DeviceBuffer d_cams(n_cams * sizeof(Projection));
  DeviceBuffer d_rays(host_rays.size() * sizeof(Vec3f));
  DeviceBuffer d_nearest(n_cams * img_px * sizeof(float));
  DeviceBuffer d_packed(n_cams * img_px * sizeof(uint64_t));
  std::vector<float> init_nearest(n_cams * img_px, std::numeric_limits<float>::infinity());
  std::vector<uint64_t> init_packed(n_cams * img_px, ~0ull);
  CopyH2DAsync(d_pts.data, surfels.data(), d_pts.bytes, stream.Handle());
  CopyH2DAsync(d_cams.data, cams.data(), d_cams.bytes, stream.Handle());
  CopyH2DAsync(d_rays.data, host_rays.data(), d_rays.bytes, stream.Handle());
  CopyH2DAsync(d_nearest.data, init_nearest.data(), d_nearest.bytes, stream.Handle());
  CopyH2DAsync(d_packed.data, init_packed.data(), d_packed.bytes, stream.Handle());

  ProjectNearest(static_cast<const Surfel*>(d_pts.data), surfels.size(), n_cams,
                 static_cast<const Projection*>(d_cams.data),
                 static_cast<const Vec3f*>(d_rays.data), static_cast<float*>(d_nearest.data), w, h,
                 stream.Handle());
  ProjectNearestWithNormals(static_cast<const Surfel*>(d_pts.data), surfels.size(), n_cams,
                            static_cast<const Projection*>(d_cams.data),
                            static_cast<const Vec3f*>(d_rays.data),
                            static_cast<uint64_t*>(d_packed.data), w, h, stream.Handle());
  stream.Synchronize();

  std::vector<float> batch_d(n_cams * img_px);
  std::vector<uint64_t> batch_p(n_cams * img_px);
  CopyD2HAsync(batch_d.data(), d_nearest.data, d_nearest.bytes, stream.Handle());
  CopyD2HAsync(batch_p.data(), d_packed.data, d_packed.bytes, stream.Handle());
  stream.Synchronize();

  // Compare bit-for-bit against single-camera launches for representative cameras in tile 0 and tile 1
  DeviceBuffer d_one_d(img_px * sizeof(float));
  DeviceBuffer d_one_p(img_px * sizeof(uint64_t));
  std::vector<float> one_d(img_px);
  std::vector<uint64_t> one_p(img_px);
  for (const size_t c : {size_t(0), size_t(15), size_t(31), size_t(32), size_t(36)}) {
    CopyH2DAsync(d_one_d.data, init_nearest.data(), d_one_d.bytes, stream.Handle());
    CopyH2DAsync(d_one_p.data, init_packed.data(), d_one_p.bytes, stream.Handle());
    ProjectNearest(static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
                   static_cast<const Projection*>(d_cams.data) + c,
                   static_cast<const Vec3f*>(d_rays.data), static_cast<float*>(d_one_d.data), w, h,
                   stream.Handle());
    ProjectNearestWithNormals(static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
                              static_cast<const Projection*>(d_cams.data) + c,
                              static_cast<const Vec3f*>(d_rays.data),
                              static_cast<uint64_t*>(d_one_p.data), w, h, stream.Handle());
    CopyD2HAsync(one_d.data(), d_one_d.data, d_one_d.bytes, stream.Handle());
    CopyD2HAsync(one_p.data(), d_one_p.data, d_one_p.bytes, stream.Handle());
    stream.Synchronize();
    Require(std::memcmp(one_d.data(), batch_d.data() + c * img_px, img_px * sizeof(float)) == 0,
            "Tiled ProjectNearest bit-parity mismatch at camera " + std::to_string(c));
    Require(std::memcmp(one_p.data(), batch_p.data() + c * img_px, img_px * sizeof(uint64_t)) == 0,
            "Tiled ProjectNearestWithNormals bit-parity mismatch at camera " + std::to_string(c));
    const float expected_center = 5.0f + float(c) * 0.1f;
    RequireNearScalar(one_d[size_t(16 * w + 16)], expected_center, 1e-3,
                      "Tiled ProjectNearest expected center depth mismatch");
  }

  // Edge case: huge max_q2 causing reach_f >= 2^32 must fall back to unbounded AABB (no int64 overflow)
  {
    std::vector<Projection> huge_cams = cams;
    huge_cams[0].max_q2 = 1e30f;
    CopyH2DAsync(d_cams.data, huge_cams.data(), d_cams.bytes, stream.Handle());
    CopyH2DAsync(d_nearest.data, init_nearest.data(), d_nearest.bytes, stream.Handle());
    ProjectNearest(static_cast<const Surfel*>(d_pts.data), surfels.size(), n_cams,
                   static_cast<const Projection*>(d_cams.data),
                   static_cast<const Vec3f*>(d_rays.data), static_cast<float*>(d_nearest.data), w,
                   h, stream.Handle());
    CopyD2HAsync(batch_d.data(), d_nearest.data, d_nearest.bytes, stream.Handle());
    stream.Synchronize();
    RequireNearScalar(batch_d[size_t(16 * w + 16)], 5.0f, 1e-3,
                      "Huge max_q2 must not overflow tile AABB and cull camera 0");
    RequireNearScalar(batch_d[size_t(15) * img_px + size_t(16 * w + 16)], 6.5f, 1e-3,
                      "Huge max_q2 in tile 0 must not cull sibling cameras in tile 0");
  }
}

struct ExplicitSchurSimpleReproj {
  double ox, oy;
  template <typename T>
  bool operator()(const T* const cam, const T* const intr, const T* const pt, T* res) const {
    // cam[0..2]: small-angle rotation (approx Rodrigues), cam[3..5]: translation
    // intr[0..3]: fx, fy, cx, cy (mixed 4-DOF block alongside 6-DOF poses exercises non-square
    // off-diagonal blocks r_sz != c_sz in CUDA explicit Schur CSR transposition).
    const T p[3] = {pt[0] + cam[1] * pt[2] - cam[2] * pt[1] + cam[3],
                    pt[1] + cam[2] * pt[0] - cam[0] * pt[2] + cam[4],
                    pt[2] + cam[0] * pt[1] - cam[1] * pt[0] + cam[5]};
    res[0] = intr[0] * (p[0] / p[2]) + intr[2] - T(ox);
    res[1] = intr[1] * (p[1] / p[2]) + intr[3] - T(oy);
    return true;
  }
};

struct ExplicitSchurIntrPrior {
  std::array<double, 4> target;
  template <typename T>
  bool operator()(const T* const intr, T* res) const {
    for (int d = 0; d < 4; ++d)
      res[d] = T(0.5) * (intr[d] - T(target[size_t(d)]));
    return true;
  }
};

void TestCeresExplicitSchurCudaParity() {
  // Build a synthetic BA problem with 96 6-DOF cameras + shared 4-DOF intrinsics and 1200 points
  // (chunks >= 1024, 568 variable Schur rows >= 512, mixed 6x4 / 4x6 off-diagonal blocks) to
  // exercise SchurEliminator's flat CSR lookup, hot-block lock-free TLS accumulation, parallel
  // preconditioner diagonal copy, CUDA explicit Schur CG, multi-step CSR reuse, and CPU parity.

  constexpr int kCams = 96;
  constexpr int kPts = 1200;
  const std::array<double, 4> gt_intr = {500.0, 505.0, 12.0, -8.0};
  std::vector<std::array<double, 6>> gt_cams(kCams);
  for (int i = 0; i < kCams; ++i) {
    const double ang = 2.0 * Pi * double(i) / double(kCams);
    gt_cams[size_t(i)] = {0.01 * std::sin(ang), 0.01 * std::cos(ang), 0.005 * std::sin(2.0 * ang),
                          -2.0 * std::cos(ang), -2.0 * std::sin(ang), 6.0 + 1.5 * std::cos(3.0 * ang)};
  }
  std::mt19937 rng(2026);
  std::uniform_real_distribution<double> uxy(-1.5, 1.5), uz(-0.5, 0.5), n_cam(-0.015, 0.015),
      n_pt(-0.05, 0.05);
  std::vector<std::array<double, 3>> gt_pts(kPts);
  for (int j = 0; j < kPts; ++j)
    gt_pts[size_t(j)] = {uxy(rng), uxy(rng), uz(rng)};

  struct Obs {
    int cam, pt;
    double ox, oy;
  };
  std::vector<Obs> obs;
  obs.reserve(size_t(kPts) * 6);
  for (int j = 0; j < kPts; ++j) {
    for (int k = 0; k < 6; ++k) {
      const int i = (j * 5 + k * 13) % kCams;
      const auto& c = gt_cams[size_t(i)];
      const auto& p = gt_pts[size_t(j)];
      const double px = p[0] + c[1] * p[2] - c[2] * p[1] + c[3];
      const double py = p[1] + c[2] * p[0] - c[0] * p[2] + c[4];
      const double pz = p[2] + c[0] * p[1] - c[1] * p[0] + c[5];
      obs.push_back({i, j, gt_intr[0] * px / pz + gt_intr[2], gt_intr[1] * py / pz + gt_intr[3]});
    }
  }

  const std::array<double, 4> init_intr = {496.0, 509.0, 10.5, -6.5};
  std::vector<std::array<double, 6>> init_cams = gt_cams;
  std::vector<std::array<double, 3>> init_pts = gt_pts;
  for (int i = 4; i < kCams; ++i)
    for (int d = 0; d < 6; ++d)
      init_cams[size_t(i)][size_t(d)] += n_cam(rng);
  for (int j = 0; j < kPts; ++j)
    for (int d = 0; d < 3; ++d)
      init_pts[size_t(j)][size_t(d)] += n_pt(rng);

  auto run_solve = [&](bool explicit_schur, int threads,
                       std::vector<std::array<double, 6>>& cams_out,
                       std::array<double, 4>& intr_out,
                       std::vector<std::array<double, 3>>& pts_out) {
    cams_out = init_cams;
    intr_out = init_intr;
    pts_out = init_pts;
    ceres::Problem problem;
    auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
    for (const auto& o : obs) {
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<ExplicitSchurSimpleReproj, 2, 6, 4, 3>(
              new ExplicitSchurSimpleReproj{o.ox, o.oy}),
          nullptr, cams_out[size_t(o.cam)].data(), intr_out.data(), pts_out[size_t(o.pt)].data());
    }
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<ExplicitSchurIntrPrior, 4, 4>(
            new ExplicitSchurIntrPrior{gt_intr}),
        nullptr, intr_out.data());
    for (int j = 0; j < kPts; ++j)
      ordering->AddElementToGroup(pts_out[size_t(j)].data(), 0);
    ordering->AddElementToGroup(intr_out.data(), 1);
    for (int i = 0; i < kCams; ++i) {
      ordering->AddElementToGroup(cams_out[size_t(i)].data(), 1);
      if (i < 4)
        problem.SetParameterBlockConstant(cams_out[size_t(i)].data());
    }
    ceres::Solver::Options opt;
    opt.linear_solver_type = ceres::ITERATIVE_SCHUR;
    opt.preconditioner_type = ceres::SCHUR_JACOBI;
    opt.use_explicit_schur_complement = explicit_schur;
    opt.linear_solver_ordering = ordering;
    opt.max_num_iterations = 50;
    opt.function_tolerance = 1e-10;
    opt.num_threads = threads;
    opt.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(opt, &problem, &summary);
    Require(summary.termination_type == ceres::CONVERGENCE,
            std::string("Ceres explicit_schur=") + (explicit_schur ? "true" : "false") +
                " failed to converge: " + summary.BriefReport());
    Require(summary.num_successful_steps >= 2,
            "Ceres explicit Schur parity test should run >= 2 LM steps to exercise CSR reuse");
    return summary.final_cost;
  };

  std::vector<std::array<double, 6>> cams_gpu, cams_gpu2, cams_gpu_1t, cams_cpu;
  std::array<double, 4> intr_gpu{}, intr_gpu2{}, intr_gpu_1t{}, intr_cpu{};
  std::vector<std::array<double, 3>> pts_gpu, pts_gpu2, pts_gpu_1t, pts_cpu;
  const double cost_cpu = run_solve(false, 1, cams_cpu, intr_cpu, pts_cpu);
  const double cost_gpu_1t = run_solve(true, 1, cams_gpu_1t, intr_gpu_1t, pts_gpu_1t);
  const double cost_gpu = run_solve(true, 4, cams_gpu, intr_gpu, pts_gpu);
  // Run a second time to confirm clean destructor cleanup and multi-threaded parity.
  const double cost_gpu2 = run_solve(true, 4, cams_gpu2, intr_gpu2, pts_gpu2);

  Require(cost_cpu < 1e-6 && cost_gpu_1t < 1e-6 && cost_gpu < 1e-6 && cost_gpu2 < 1e-6,
          "Ceres Schur CG did not converge to near-zero cost");
  double max_cam_diff = 0.0;
  double max_1t_diff = 0.0;
  double max_repeat_diff = 0.0;
  for (int i = 0; i < kCams; ++i)
    for (int d = 0; d < 6; ++d) {
      max_cam_diff = std::max(max_cam_diff,
                              std::abs(cams_gpu[size_t(i)][size_t(d)] - cams_cpu[size_t(i)][size_t(d)]));
      max_1t_diff = std::max(max_1t_diff,
                             std::abs(cams_gpu_1t[size_t(i)][size_t(d)] - cams_cpu[size_t(i)][size_t(d)]));
      max_repeat_diff = std::max(max_repeat_diff,
                                 std::abs(cams_gpu[size_t(i)][size_t(d)] - cams_gpu2[size_t(i)][size_t(d)]));
    }
  Require(max_cam_diff < 1e-4 && max_1t_diff < 1e-4,
          "CUDA explicit Schur CG camera parameters diverged from implicit CPU CG: max_diff=" +
              std::to_string(max_cam_diff));
  double max_intr_diff = 0.0;
  for (int d = 0; d < 4; ++d) {
    max_intr_diff = std::max(max_intr_diff, std::abs(intr_gpu[size_t(d)] - intr_cpu[size_t(d)]));
    max_repeat_diff = std::max(max_repeat_diff, std::abs(intr_gpu[size_t(d)] - intr_gpu2[size_t(d)]));
  }
  Require(max_intr_diff < 1e-3,
          "CUDA explicit Schur CG mixed 4-DOF intrinsics diverged from CPU CG: max_diff=" +
              std::to_string(max_intr_diff));
  Require(std::abs(cost_gpu - cost_gpu2) < 1e-9 && max_repeat_diff < 1e-4,
          "Multi-threaded SchurEliminator + CUDA CG drifted across repeated solves: "
          "cost_gpu=" +
              std::to_string(cost_gpu) + " cost_gpu2=" + std::to_string(cost_gpu2) +
              " max_repeat_diff=" + std::to_string(max_repeat_diff));
}

void TestSupervisionLasCachePlanAndFallback() {
  constexpr size_t GiB = size_t(1) << 30;
  constexpr size_t MiB = size_t(1) << 20;

  // 1. Residency budget rules across cache_mb and VRAM regimes.
  Require(LasResidentBudgetBytes(0, 24 * GiB) == 0, "cache_mb=0 must disable GPU residency");
  Require(LasResidentBudgetBytes(-1, 24 * GiB) == 0, "negative cache_mb must disable GPU residency");
  Require(LasResidentBudgetBytes(1, 24 * GiB) == 1 * MiB,
          "cache_mb=1 must honor explicit 1 MiB user cap");
  Require(LasResidentBudgetBytes(2048, 24 * GiB) == 2048 * MiB,
          "cache_mb=2048 must not trigger >=4096 adaptive boost");
  Require(LasResidentBudgetBytes(4096, 24 * GiB) == (24 * GiB) * 60 / 100,
          "cache_mb=4096 on 24 GiB must allow 60% adaptive residency (~14.4 GiB)");
  Require(LasResidentBudgetBytes(4096, 6 * GiB) == 3 * GiB,
          "cache_mb=4096 on 6 GiB must preserve 3 GiB headroom");
  Require(LasResidentBudgetBytes(4096, 2 * GiB) == 512 * MiB,
          "cache_mb=4096 on <=3 GiB must stay at free/4");

  // 2. Post-resident < 2 GiB guard drops residency and expands slab capacity after release.
  {
    const auto tight = EvaluateLasSlabPlan(1900 * MiB, 1000, true);
    Require(!tight.keep_resident, "Post-resident free VRAM < 2 GiB must release resident buffer");
    const auto released = EvaluateLasSlabPlan(8 * GiB, 1000, false);
    Require(!released.keep_resident && released.own_capacity > tight.own_capacity,
            "Releasing resident buffer must increase slab own_capacity");
  }

  // 3. Skewed histogram bin exceeding post-resident own_capacity triggers resident release fallback.
  {
    const auto post = EvaluateLasSlabPlan(3 * GiB, 0, true);
    Require(post.keep_resident && post.own_capacity > 0, "3 GiB free with max_bin=0 should keep resident");
    const uint64_t skewed_max_bin = uint64_t(post.own_capacity) + 1;
    const auto overloaded = EvaluateLasSlabPlan(3 * GiB, skewed_max_bin, true);
    Require(!overloaded.keep_resident,
            "max_bin > post-resident own_capacity must release resident buffer to fall back");
    const auto fallback = EvaluateLasSlabPlan(10 * GiB, skewed_max_bin, false);
    Require(skewed_max_bin <= fallback.own_capacity,
            "Re-queried VRAM after releasing resident buffer must fit the skewed histogram bin");
  }

  // 4. Huge VRAM clamps capacity to MaxSlabPoints (64,000,000).
  {
    const auto huge = EvaluateLasSlabPlan(80 * GiB, 1000000, true);
    Require(huge.keep_resident && huge.capacity == 64000000ULL && huge.own_capacity == 48000000ULL,
            "Huge VRAM must clamp slab capacity to MaxSlabPoints");
  }

  // 5. Live LasSurfelCache smoke test in both GPU-resident (4096 MiB) and disk-streaming (1 MiB) modes.
  {
    const fs::path tmp = fs::temp_directory_path() / "geosunpre_unit_las_cache_modes";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    const Eigen::Vector3d origin(0.0, 0.0, 0.0);
    const Eigen::Vector3d scale(0.001, 0.001, 0.001);
    std::vector<LasPoint> records;
    records.reserve(60000);  // 60,000 * 20 B = 1.2 MB > 1 MiB -> forces disk-streaming at cache_mb=1
    for (int i = 0; i < 60000; ++i) {
      LasPoint p{};
      const int gx = i % 300;
      const int gy = i / 300;
      p.raw = {gx * 20, gy * 20, 5000};
      p.classification = 2;
      p.rgb = {30000, 30000, 30000};
      records.push_back(p);
    }
    const fs::path las_path = tmp / "plane.las";
    WriteSyntheticLas12Format2(las_path, origin, scale, records);
    const LasHeader header = ReadLasHeader(las_path);

    {
      LasSurfelCache gpu_cache(las_path, header, tmp / "scratch_gpu", 4096);
      gpu_cache.Finish();
    }
    {
      LasSurfelCache stream_cache(las_path, header, tmp / "scratch_stream", 1);
      stream_cache.Finish();
    }
    fs::remove_all(tmp, ec);
  }
}

void TestSupervisionLasProjSparsePackParity() {
  std::vector<uint8_t> packed;
  std::mt19937 rng(42);
  for (const size_t n : std::vector<size_t>{0, 1, 63, 64, 65, 127, 128, 129, 1000, 320 * 240}) {
    for (int mode = 0; mode < 4; ++mode) {
      std::vector<uint16_t> depths(n, 0);
      std::vector<uint32_t> normals(n, 0);
      for (size_t i = 0; i < n; ++i) {
        if (mode == 1) {
          depths[i] = uint16_t(100 + (i % 60000));
          normals[i] = uint32_t(0x80000000u | (i & 0x7FFFFFFFu));
        } else if (mode == 2) {
          if (i % 3 == 0)
            depths[i] = uint16_t(500 + (i % 40000));
          // normals stay 0
        } else if (mode == 3) {
          if ((rng() % 5) == 0) {
            depths[i] = uint16_t(1 + (rng() % 65000));
            if ((rng() % 3) != 0)
              normals[i] = uint32_t(1 + (rng() % 0xFFFFFFFEu));
          }
        }
      }
      PackLasProjectionRecord(depths.data(), normals.data(), n, packed);
      std::vector<float> out_d(n, -1.0f);
      std::vector<uint32_t> out_n(n, 0xDEADBEEFu);
      UnpackLasProjectionRecord(packed.data(), packed.size(), n, out_d.data(), out_n.data());
      for (size_t i = 0; i < n; ++i) {
        const float expected_d = depths[i] ? float(depths[i]) * 0.001f : 0.0f;
        Require(out_d[i] == expected_d && out_n[i] == normals[i],
                "Pack/UnpackLasProjectionRecord mismatch at n=" + std::to_string(n) +
                    " mode=" + std::to_string(mode));
      }
    }
  }

  // Verify corruption detection.
  std::vector<uint16_t> d65(65, 0);
  std::vector<uint32_t> n65(65, 0);
  d65[0] = 1500;
  n65[64] = 0x12345678u;
  PackLasProjectionRecord(d65.data(), n65.data(), 65, packed);
  std::vector<float> od(65);
  std::vector<uint32_t> on(65);
  auto expect_throw = [&](const std::vector<uint8_t>& bad, const char* what) {
    bool threw = false;
    try {
      UnpackLasProjectionRecord(bad.data(), bad.size(), 65, od.data(), on.data());
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, std::string("UnpackLasProjectionRecord failed to reject ") + what);
  };
  {
    auto trunc = packed;
    trunc.pop_back();
    expect_throw(trunc, "truncated record");
  }
  {
    auto bad_tail = packed;
    // Flip bit 65 (invalid trailing bit in word 1) in depth_bits.
    uint64_t word1 = 0;
    std::memcpy(&word1, bad_tail.data() + 8 + sizeof(uint64_t), sizeof(uint64_t));
    word1 |= uint64_t(1) << 1;
    std::memcpy(bad_tail.data() + 8 + sizeof(uint64_t), &word1, sizeof(uint64_t));
    expect_throw(bad_tail, "trailing bitmask out of range");
  }
  {
    auto bad_cnt = packed;
    uint32_t nd = 99;
    std::memcpy(bad_cnt.data(), &nd, sizeof(uint32_t));
    expect_throw(bad_cnt, "mismatched count header");
  }
}

void TestLasExportLasPlyHashReduceParity() {
  const fs::path tmp = fs::temp_directory_path() / "geosunpre_unit_las_hash_reduce";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& w) -> std::array<int32_t, 3> {
    return {int32_t(std::llround((w.x() - origin.x()) / scale.x())),
            int32_t(std::llround((w.y() - origin.y()) / scale.y())),
            int32_t(std::llround((w.z() - origin.z()) / scale.z()))};
  };
  // > 4096 points so multi-slice LocalAggTable path runs, with many duplicate voxel keys across
  // slices and distance tiers, plus double-buffered reach_cache vs direct ScanLas parity.
  std::vector<LasPoint> records;
  records.reserve(20000);
  for (int i = 0; i < 20000; ++i) {
    LasPoint p{};
    const int cluster = i % 750;
    const double wx = -3.0 + 0.15 * (cluster % 40) + 0.002 * (i % 7);
    const double wy = -2.0 + 0.15 * ((cluster / 40) % 20) + 0.002 * (i % 5);
    const double wz = 3.0 + 0.6 * (cluster % 15);
    p.raw = to_raw(Eigen::Vector3d(wx, wy, wz));
    p.classification = 2;
    p.rgb = {static_cast<uint16_t>((500 + i * 17) & 0xFFFF),
             static_cast<uint16_t>((20000 + i * 31) & 0xFFFF),
             static_cast<uint16_t>((40000 - i * 23) & 0xFFFF)};
    records.push_back(p);
  }
  const fs::path las_path = tmp / "multi.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(2);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.1, 0.0, 0.0));
  model.images[1].camera = 1;
  model.images[1].registered = true;
  model.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.1, 0.0, 0.0));

  const fs::path ply_seq = tmp / "seq.ply";
  const fs::path ply_par = tmp / "par.ply";
  const fs::path ply_reach = tmp / "reach.ply";
  const Json rep_seq = ExportLasPly(las_path, header, ply_seq, 0.25, &model, {}, {}, nullptr, 1);
  const Json rep_par = ExportLasPly(las_path, header, ply_par, 0.25, &model, {}, {}, nullptr, 4);

  LasReachData reach;
  reach.coordinates_file = tmp / "coords.cache";
  reach.rgb_file = tmp / "rgb.cache";
  reach.source_metadata = FileMetadata(las_path);
  reach.total_records = header.count;
  reach.kept_count = records.size();
  reach.has_rgb = true;
  {
    std::ofstream c_out(reach.coordinates_file, std::ios::binary);
    std::ofstream r_out(reach.rgb_file, std::ios::binary);
    for (const auto& p : records) {
      c_out.write(reinterpret_cast<const char*>(p.raw.data()), sizeof(p.raw));
      r_out.write(reinterpret_cast<const char*>(p.rgb.data()), sizeof(p.rgb));
    }
  }
  const Json rep_reach =
      ExportLasPly(las_path, header, ply_reach, 0.25, &model, {}, {}, &reach, 4);
  Require(rep_seq.at("points") == rep_par.at("points") &&
              rep_seq.at("points") == rep_reach.at("points") &&
              rep_seq.at("voxel_points_before_cap") == rep_par.at("voxel_points_before_cap") &&
              rep_seq.at("voxel_points_before_cap") == rep_reach.at("voxel_points_before_cap"),
          "Hash-reduced ExportLasPly counts differ from sequential / reach_cache baseline");

  auto read_file_bytes = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read PLY file: " + p.string());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  const auto b_seq = read_file_bytes(ply_seq);
  const auto b_par = read_file_bytes(ply_par);
  const auto b_reach = read_file_bytes(ply_reach);
  Require(b_seq == b_par && b_seq == b_reach,
          "Hash-reduced multi-worker / reach_cache PLY output is not byte-identical");

  // Verify ExportLasPly honors custom cap_resolver below 100k without silent clamping.
  const fs::path ply_low_cap = tmp / "low_cap.ply";
  const Json rep_low_cap = ExportLasPly(
      las_path, header, ply_low_cap, 0.25, &model,
      [](uint64_t) -> uint64_t { return 250ULL; }, {}, nullptr, 2);
  Require(rep_low_cap.at("points").get<uint64_t>() == 250ULL,
          "ExportLasPly must honor custom cap_resolver below 100000");

  // Verify ExportLasPly honors custom cap_resolver above MaxPlyPoints without clamping cap_limit.
  const fs::path ply_hi_cap = tmp / "hi_cap.ply";
  const Json rep_hi_cap = ExportLasPly(
      las_path, header, ply_hi_cap, 0.25, &model,
      [](uint64_t) -> uint64_t { return 5000000ULL; }, {}, nullptr, 2);
  Require(rep_hi_cap.at("max_points").get<uint64_t>() == 5000000ULL,
          "ExportLasPly must honor custom cap_resolver above MaxPlyPoints");

  fs::remove_all(tmp, ec);
}

void TestStaticMasksFusedDownsampleParity() {
  using namespace static_masks_internal;
  std::mt19937 rng(777);
  struct DimCase {
    int sw, sh, dw, dh;
  };
  for (const auto& dc : std::vector<DimCase>{
           {137, 103, 41, 33}, {120, 80, 120, 80}, {300, 400, 50, 66}, {300, 400, 100, 128}}) {
    Image mask = Image::Create(dc.sw, dc.sh, 1, PixelType::U8, false);
    Image domain = Image::Create(dc.sw, dc.sh, 1, PixelType::U8, false);
    const std::array<uint8_t, 3> vals{0, 128, 255};
    for (size_t i = 0; i < mask.bytes.size(); ++i) {
      mask.bytes[i] = vals[rng() % 3];
      domain.bytes[i] = (rng() % 4 == 0) ? 0 : 255;
    }

    // 1. Nearest with domain, == 0 and == 255
    {
      const Image ref = Resize(AndU8(EqU8(mask, 0), domain), dc.dw, dc.dh, ResizeMode::Nearest);
      const Image got = SampleMaskPredicateNearest(mask, &domain, 0, true, dc.dw, dc.dh);
      Require(ref.bytes == got.bytes, "SampleMaskPredicateNearest (==0 with domain) mismatch");
    }
    {
      const Image ref = Resize(AndU8(EqU8(mask, 255), domain), dc.dw, dc.dh, ResizeMode::Nearest);
      const Image got = SampleMaskPredicateNearest(mask, &domain, 255, true, dc.dw, dc.dh);
      Require(ref.bytes == got.bytes, "SampleMaskPredicateNearest (==255 with domain) mismatch");
    }
    // 2. Area with domain (== 0), without domain (== 128), and without domain (!= 255)
    {
      const Image ref = Resize(AndU8(EqU8(mask, 0), domain), dc.dw, dc.dh, ResizeMode::Area);
      const Image got = DownsampleMaskPredicateArea(mask, &domain, 0, true, dc.dw, dc.dh);
      Require(ref.bytes == got.bytes, "DownsampleMaskPredicateArea (==0 with domain) mismatch");
    }
    {
      const Image ref = Resize(EqU8(mask, 128), dc.dw, dc.dh, ResizeMode::Area);
      const Image got = DownsampleMaskPredicateArea(mask, nullptr, 128, true, dc.dw, dc.dh);
      Require(ref.bytes == got.bytes, "DownsampleMaskPredicateArea (==128) mismatch");
    }
    {
      const Image ref = Resize(NeqU8(mask, 255), dc.dw, dc.dh, ResizeMode::Area);
      const Image got = DownsampleMaskPredicateArea(mask, nullptr, 255, false, dc.dw, dc.dh);
      Require(ref.bytes == got.bytes, "DownsampleMaskPredicateArea (!=255) mismatch");
    }
  }
}

void TestFrontendRimSemanticAndTemporalFill() {
  constexpr int S = 64;
  Image dom = Image::Create(S, S, 1, PixelType::U8, false);
  Image rim = Image::Create(S, S, 1, PixelType::U8, true);
  Image outer = Image::Create(S, S, 1, PixelType::U8, true);
  for (int y = 0; y < S; ++y) {
    for (int x = 0; x < S; ++x) {
      const double r = std::hypot(x - 31.5, y - 31.5);
      const bool inside = r <= 28.0;
      dom.At<uint8_t>(y, x) = inside ? 255 : 0;
      if (!inside || r >= 24.0)
        rim.At<uint8_t>(y, x) = 255;
      if (inside && r >= 18.0)
        outer.At<uint8_t>(y, x) = 255;
    }
  }

  Image people = Image::Create(S, S, 1, PixelType::U8, true);
  // 1) Interior pedestrian at center (30..34, 30..34): must NOT enter rim_person or grow.
  for (int y = 30; y < 34; ++y)
    for (int x = 30; x < 34; ++x)
      people.At<uint8_t>(y, x) = 255;
  // 2) Rim operator seed near left rim (x=6..9, y=30..36)
  for (int y = 30; y < 36; ++y)
    for (int x = 6; x < 10; ++x)
      people.At<uint8_t>(y, x) = 255;

  std::vector<float> prob(S * S, 0.01f);
  // Connected shirt extension in outer_band (x=10..13, y=30..36) with weak prob 0.28 >= 0.25.
  for (int y = 30; y < 36; ++y)
    for (int x = 10; x < 14; ++x)
      prob[size_t(y) * S + size_t(x)] = 0.28f;
  // Disconnected patch in outer_band (y=8..11, x=30..33) must NOT be seeded if not in rim_zone.
  for (int y = 8; y < 11; ++y)
    for (int x = 30; x < 33; ++x)
      prob[size_t(y) * S + size_t(x)] = 0.30f;
  // Center background around interior pedestrian with weak prob must NOT grow (outside outer_band).
  for (int y = 28; y < 36; ++y)
    for (int x = 28; x < 36; ++x)
      prob[size_t(y) * S + size_t(x)] = 0.40f;

  Image rim_curr, sem_weak;
  const size_t grown = GrowRimPeopleFromProb(
      people, rim_curr, sem_weak, prob.data(), dom.View(), rim.View(), outer.View(),
      0.35f, 0.25f, 0.20);
  Require(grown == 24, "Expected exactly 4x6=24 connected shirt pixels to grow");
  Require(people.At<uint8_t>(32, 12) == 255, "Connected rim prob shirt pixel must be masked");
  Require(people.At<uint8_t>(9, 31) == 0, "Disconnected outer_band patch must not be masked");
  Require(people.At<uint8_t>(29, 29) == 0, "Interior background outside outer_band must stay static");
  Require(rim_curr.At<uint8_t>(32, 32) == 0, "Interior pedestrian must not enter rim_person");
  Require(rim_curr.At<uint8_t>(32, 12) == 255, "Rim operator must appear in rim_person");

  // Bilateral temporal bracket fill: prev & next have rim_person at (x=6..9, y=26..29) in outer_band, curr lost it.
  Image rim_prev = rim_curr;
  Image rim_next = rim_curr;
  for (int y = 26; y < 30; ++y) {
    for (int x = 6; x < 10; ++x) {
      rim_prev.At<uint8_t>(y, x) = 255;
      rim_next.At<uint8_t>(y, x) = 255;
    }
  }
  Image transient = people;
  const bool filled = ApplyRimTemporalFill(transient, rim_curr, sem_weak, &rim_prev, 1.0,
                                           &rim_next, 1.0, outer.View(), 1);
  Require(filled, "Expected bilateral temporal bracket fill to restore shrunken rim pixels");
  Require(transient.At<uint8_t>(27, 8) == 255, "Bracketed rim pixel should be filled in transient");
  Require(transient.At<uint8_t>(29, 29) == 0, "Interior background must remain untouched after temporal fill");

  // Unilateral neighbor when rim_curr is completely empty must NOT smear pedestrian onto curr.
  Image empty_rim = Image::Create(S, S, 1, PixelType::U8, true);
  Image transient_empty = Image::Create(S, S, 1, PixelType::U8, true);
  Image weak_all = outer;
  const bool filled_unilateral = ApplyRimTemporalFill(
      transient_empty, empty_rim, weak_all, &rim_prev, 1.0, nullptr, -1.0, outer.View(), 1);
  Require(!filled_unilateral && CountNonZero(transient_empty) == 0,
          "Unilateral neighbor must not fill empty rim_curr");
}

void TestFrontendMasksSmallProbPostProcessAndClassIsolation() {
  // Part A: 64x64 direct square (aux 16x16), testing Review Focus #3, Option C isolation,
  // zero-dilation sky wire sharpness, and transient-over-sky priority.
  constexpr int S = 64;
  constexpr int A = 16;
  const size_t plane = size_t(S) * size_t(S);
  std::vector<float> probs(9 * plane, 0.0f);
  auto set_prob = [&](int cls, int x0, int y0, int x1, int y1, float v) {
    for (int y = y0; y < y1; ++y)
      for (int x = x0; x < x1; ++x)
        probs[size_t(cls) * plane + size_t(y) * S + size_t(x)] = v;
  };
  // Class 8 (valid) = 1.0 everywhere.
  set_prob(8, 0, 0, S, S, 1.0f);

  Image dom_full = Image::Create(S, S, 1, PixelType::U8, false);
  for (int y = 0; y < S; ++y)
    for (int x = 0; x < S; ++x)
      dom_full.At<uint8_t>(y, x) = (std::hypot(x - 31.5, y - 31.5) <= 30.0) ? 255 : 0;

  Image dom_aux = Image::Create(A, A, 1, PixelType::U8, false);
  Image rim_aux = Image::Create(A, A, 1, PixelType::U8, true);
  Image outer_aux = Image::Create(A, A, 1, PixelType::U8, true);
  for (int y = 0; y < A; ++y) {
    for (int x = 0; x < A; ++x) {
      const double r = std::hypot(x - 7.5, y - 7.5);
      const bool inside = r <= 7.2;
      dom_aux.At<uint8_t>(y, x) = inside ? 255 : 0;
      if (!inside || r >= 5.6)
        rim_aux.At<uint8_t>(y, x) = 255;
      if (inside && r >= 4.0)
        outer_aux.At<uint8_t>(y, x) = 255;
    }
  }

  // 1) Interior static robot blob (p_person = 0.356, not in rim_zone, no >= 0.50 core):
  //    centered around full (20..28, 20..28) -> aux (5..6, 5..6).
  set_prob(0, 20, 20, 28, 28, 0.356f);

  // 2) Interior person core (p_person = 0.85) at full (36..44, 36..44) -> aux (9..10, 9..10),
  //    connected to faint limb (p_person = 0.30) at full (44..48, 36..40) -> aux (11, 9).
  set_prob(0, 36, 36, 44, 44, 0.85f);
  set_prob(0, 44, 36, 48, 40, 0.30f);

  // 3) Disconnected interior noise (p_person = 0.30) at full (20..24, 36..40) -> aux (5, 9).
  set_prob(0, 20, 36, 24, 40, 0.30f);

  // 4) Rim operator seed (p_person = 0.40) in rim_zone at left edge full (4..8, 28..36) -> aux (1, 7..8),
  //    connected to weak torso (p_person = 0.28) in outer_band at full (8..12, 28..36) -> aux (2, 7..8).
  set_prob(0, 4, 28, 8, 36, 0.40f);
  set_prob(0, 8, 28, 12, 36, 0.28f);

  // 5) Option C class isolation: high vehicle (cls 1) & glass (cls 5) at interior (24..32, 40..48).
  set_prob(1, 24, 40, 28, 48, 0.99f);
  set_prob(5, 28, 40, 32, 48, 0.99f);

  // 6) Sky (cls 3) at top (24..40, 8..16) with a 1-px vertical wire gap at x=31 (p_sky = 0.0),
  //    plus sky overlapping interior person at (36..40, 36..40) (p_sky = 0.90, p_person = 0.85).
  set_prob(3, 24, 8, 40, 16, 0.90f);
  set_prob(3, 31, 8, 32, 16, 0.0f);
  set_prob(3, 36, 36, 40, 40, 0.90f);

  SquareInputTransform direct_t{};
  direct_t.size = S;
  direct_t.content_w = S;
  direct_t.content_h = S;
  direct_t.letterboxed = false;

  GroundingMaskStats stats{};
  const auto res = BuildGroundingMaskFromProbs(
      probs.data(), S, direct_t, dom_full.View(), dom_aux.View(),
      rim_aux.View(), outer_aux.View(), stats);
  const Image transient_full =
      FinalizeTransientFull(res.person_core_full.View(), res.people_aux.View(), 0);

  // Static robot blob must have ZERO masked pixels.
  for (int y = 20; y < 28; ++y)
    for (int x = 20; x < 28; ++x)
      Require(transient_full.At<uint8_t>(y, x) == 0,
              "Interior static robot blob (p=0.356) must not be masked");

  // Connected faint limb must be included; disconnected interior noise must stay 0.
  Require(res.people_aux.At<uint8_t>(9, 11) == 255,
          "Faint limb connected to interior person core must grow");
  Require(transient_full.At<uint8_t>(38, 46) == 255,
          "Faint limb must appear in finalized transient_full");
  Require(res.people_aux.At<uint8_t>(9, 5) == 0 && transient_full.At<uint8_t>(38, 22) == 0,
          "Disconnected interior weak noise must stay static");

  // Rim operator seed + connected outer_band torso must be recovered.
  Require(res.people_aux.At<uint8_t>(7, 1) == 255 && res.people_aux.At<uint8_t>(7, 2) == 255,
          "Rim operator seed (0.40) and connected outer_band (0.28) must be recovered");
  Require(stats.rim_grown_pixels >= 4 && stats.interior_grown_pixels >= 1,
          "Stats should count both rim and interior grown pixels");

  // Option C isolation: vehicle (0.99) and glass (0.99) must produce ZERO transient and ZERO sky.
  for (int y = 40; y < 48; ++y) {
    for (int x = 24; x < 32; ++x) {
      Require(transient_full.At<uint8_t>(y, x) == 0,
              "Vehicle and glass classes must not enter transient mask (Option C)");
      Require(res.sky_full.At<uint8_t>(y, x) == 0,
              "Vehicle and glass classes must not enter sky mask (Option C)");
    }
  }

  // Sky zero-dilation: 1-px wire at x=31 stays 0 while flanking x=30 and x=32 are 255.
  Require(res.sky_full.At<uint8_t>(12, 30) == 255 && res.sky_full.At<uint8_t>(12, 32) == 255 &&
              res.sky_full.At<uint8_t>(12, 31) == 0,
          "Sky mask must preserve 1-px wire gap with zero dilation");

  // Transient-over-sky overlap: person core is 255 so transient_full overrides sky.
  Require(res.sky_full.At<uint8_t>(38, 38) == 255 && transient_full.At<uint8_t>(38, 38) == 255,
          "Overlapping person+sky must mark transient_full so transient overrides sky");

  // Part B (Review Focus #2): Letterboxed input (64x32 content at pad_y=16) with poison 1.0 in padding.
  std::vector<float> lb_probs(9 * plane, 0.0f);
  for (int y = 0; y < S; ++y) {
    const bool in_pad = (y < 16 || y >= 48);
    for (int x = 0; x < S; ++x) {
      const size_t idx = size_t(y) * S + size_t(x);
      lb_probs[0 * plane + idx] = in_pad ? 1.0f : 0.0f;  // person poison in padding
      lb_probs[3 * plane + idx] = in_pad ? 1.0f : 0.0f;  // sky poison in padding
      lb_probs[8 * plane + idx] = 1.0f;
    }
  }
  SquareInputTransform lb_t{};
  lb_t.size = S;
  lb_t.pad_x = 0;
  lb_t.pad_y = 16;
  lb_t.content_w = S;
  lb_t.content_h = 32;
  lb_t.letterboxed = true;

  Image lb_dom_full = Image::Create(64, 32, 1, PixelType::U8, false);
  std::fill(lb_dom_full.bytes.begin(), lb_dom_full.bytes.end(), uint8_t(255));
  Image lb_dom_aux = Image::Create(16, 8, 1, PixelType::U8, false);
  std::fill(lb_dom_aux.bytes.begin(), lb_dom_aux.bytes.end(), uint8_t(255));
  Image lb_rim_aux = Image::Create(16, 8, 1, PixelType::U8, true);
  Image lb_outer_aux = Image::Create(16, 8, 1, PixelType::U8, true);
  GroundingMaskStats lb_stats{};
  const auto lb_res = BuildGroundingMaskFromProbs(
      lb_probs.data(), S, lb_t, lb_dom_full.View(), lb_dom_aux.View(),
      lb_rim_aux.View(), lb_outer_aux.View(), lb_stats);
  const Image lb_transient =
      FinalizeTransientFull(lb_res.person_core_full.View(), lb_res.people_aux.View(), 2);
  Require(lb_res.person_core_full.width == 64 && lb_res.person_core_full.height == 32 &&
              lb_res.sky_full.width == 64 && lb_res.sky_full.height == 32,
          "Letterboxed grounding output must match content rect dimensions");
  Require(CountNonZero(lb_res.person_core_full) == 0 && CountNonZero(lb_res.sky_full) == 0 &&
              CountNonZero(lb_transient) == 0,
          "Poison letterbox padding must not leak into uncropped grounding masks");
}

void TestKeypointDetectorBorderAndRuntimeParsing() {
  // 1) KeypointDetector GPU RadixSort ordering (value desc, index asc) & border -INF subpixel.
  constexpr int W = 8, H = 8;
  std::vector<float> grid(size_t(W * H), -10.0f);
  grid[0 * W + 0] = -2.0f;   // Border corner peak with negative logit (must NOT be pulled < 0.5)
  grid[0 * W + 1] = -3.0f;   // In-bounds right neighbor
  grid[1 * W + 0] = -3.0f;   // In-bounds bottom neighbor
  grid[2 * W + 2] = 3.0f;    // Positive peak (#0, disjoint from 3x3 of (0,0) and ties)
  grid[2 * W + 5] = -1.5f;   // Negative tie peak (#1, index 21)
  grid[5 * W + 5] = -1.5f;   // Negative tie peak (#2, index 45)

  const Tensor logits = Tensor::Float({1, 1, H, W}, grid.data(), grid.size());
  const auto pts = DetectKeypoints(logits, W, H, 4);
  Require(pts.size() == 4, "Expected 4 detected keypoints");
  auto to_px = [&](const std::array<float, 3>& p) -> std::pair<double, double> {
    return {(double(p[0]) + 1.0) * 0.5 * W, (double(p[1]) + 1.0) * 0.5 * H};
  };
  const auto [x0, y0] = to_px(pts[0]);
  const auto [x1, y1] = to_px(pts[1]);
  const auto [x2, y2] = to_px(pts[2]);
  const auto [x3, y3] = to_px(pts[3]);
  Require(std::abs(x0 - 2.5) < 0.1 && std::abs(y0 - 2.5) < 0.1,
          "Top keypoint should be (2, 2)");
  Require(std::abs(x1 - 5.5) < 0.1 && std::abs(y1 - 2.5) < 0.1,
          "Tie-break must put smaller index (5, 2) before (5, 5)");
  Require(std::abs(x2 - 5.5) < 0.1 && std::abs(y2 - 5.5) < 0.1,
          "Third keypoint should be (5, 5)");
  Require(x3 >= 0.5 && x3 < 1.0 && y3 >= 0.5 && y3 < 1.0,
          "Border corner peak with negative logit must stay in-bounds [0.5, 1.0)");

  // 2) ReadJson supports UTF-8 BOM.
  const fs::path tmp = fs::temp_directory_path() / "geosunpre_unit_bom_runtime";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  const fs::path bom_json = tmp / "bom.json";
  {
    std::ofstream out(bom_json, std::ios::binary);
    const char payload[] = "\xEF\xBB\xBF{\"k\": 42}";
    out.write(payload, sizeof(payload) - 1);
  }
  const Json parsed = ReadJson(bom_json);
  Require(parsed.at("k").get<int>() == 42, "ReadJson must strip UTF-8 BOM");
  fs::remove_all(tmp, ec);

  // 3) Arguments::Integer rejects > INT_MAX with std::invalid_argument.
  Arguments args({"geosunpre", "run", "--ply-max-points", "99999999999"});
  bool threw_invalid = false;
  try {
    (void)args.Integer("--ply-max-points", 100);
  } catch (const std::invalid_argument&) {
    threw_invalid = true;
  }
  Require(threw_invalid, "Arguments::Integer overflow must throw std::invalid_argument");
}

void TestSupervisionRequantizeDepthAfterMasking() {
  // 1) Partial masking: remove far OOB pixel (50 m) so retained [2 m, 10 m] spans [1311, 65535].
  constexpr int N = 1101;
  Image md = Image::Create(N, 1, 1, PixelType::F32, false);
  Image dp = Image::Create(N, 1, 1, PixelType::U16, false);
  for (int i = 0; i < 500; ++i) {
    md.Data<float>()[i] = 2.0f;
    dp.Data<uint16_t>()[i] = 2000;
  }
  for (int i = 500; i < 600; ++i) {
    md.Data<float>()[i] = 6.0f;
    dp.Data<uint16_t>()[i] = 10000;
  }
  for (int i = 600; i < 1100; ++i) {
    md.Data<float>()[i] = 10.0f;
    dp.Data<uint16_t>()[i] = 15000;
  }
  md.Data<float>()[1100] = 50.0f;
  dp.Data<uint16_t>()[1100] = 0;  // masked by OOB / indoor sky
  double min_d = 0.0, max_d = 0.0;
  RequantizeDepthU16AfterMasking(md, dp, min_d, max_d);
  RequireNearScalar(min_d, 2.0, 1e-6, "Requantized min_distance_m must match retained p0.1");
  RequireNearScalar(max_d, 10.0, 1e-6, "Requantized max_distance_m must match retained p99.9");
  Require(dp.Data<uint16_t>()[0] == 1311, "Retained min depth must map to 1311");
  Require(dp.Data<uint16_t>()[550] == 33423,
          "Retained mid depth must map to midpoint of [1311, 65535]");
  Require(dp.Data<uint16_t>()[1099] == 65535, "Retained max depth must map to 65535");
  Require(dp.Data<uint16_t>()[1100] == 0, "Masked depth pixel must stay 0");

  // 2) Full masking: all depth pixels zeroed -> bounds become 0.0.
  for (int i = 0; i < N; ++i)
    dp.Data<uint16_t>()[i] = 0;
  min_d = 2.0;
  max_d = 10.0;
  RequantizeDepthU16AfterMasking(md, dp, min_d, max_d);
  Require(min_d == 0.0 && max_d == 0.0, "All-masked depth must zero min_distance_m/max_distance_m");
  for (int i = 0; i < N; ++i)
    Require(dp.Data<uint16_t>()[i] == 0, "All-masked depth pixels must stay 0");

  // 3) Below min_valid_pixels (256) threshold -> zero entire depth_u16 and bounds.
  for (int i = 0; i < N; ++i)
    dp.Data<uint16_t>()[i] = (i < 100) ? uint16_t(5000) : uint16_t(0);
  min_d = 2.0;
  max_d = 10.0;
  RequantizeDepthU16AfterMasking(md, dp, min_d, max_d);
  Require(min_d == 0.0 && max_d == 0.0,
          "Retained depth pixels < 256 must zero min_distance_m/max_distance_m");
  for (int i = 0; i < N; ++i)
    Require(dp.Data<uint16_t>()[i] == 0,
            "Retained depth pixels < 256 must zero entire depth_u16 frame");
}

void TestRigLinkWorldOriginTranslationInvariance() {
  // Verify RigLink + RigExtrinsic + PredictCompanionPose are strictly world-origin invariant
  // under asynchronous rig frames: translating the world by +120/-250/+45 m must yield identical
  // optimized camera centers (to < 1e-5 m), and a 25 mm cantilever error on a single frame far
  // from the world origin must be pulled back to < 3 mm rather than canceled by lever-arm rotation.
  const Camera cam0 = MakeFisheyeCamera(0);
  const Camera cam1 = MakeFisheyeCamera(1);
  Pose gt_rig;
  gt_rig.Set(
      Eigen::Quaterniond(Eigen::AngleAxisd(0.14, Eigen::Vector3d(0.2, 0.95, -0.25).normalized())),
      Eigen::Vector3d(0.095, -0.012, 0.008));

  auto run_with_shift = [&](const Eigen::Vector3d& world_shift) {
    const size_t n_frames = 8;
    const size_t n_images = n_frames * 2;
    Reconstruction model;
    model.cameras = {cam0, cam1};
    model.images.resize(n_images);
    std::vector<Eigen::Vector3d> nav(n_images);
    std::vector<RigFrame> frames;
    std::vector<Eigen::Vector3d> gt_centers(n_images);

    for (size_t f = 0; f < n_frames; ++f) {
      const double t = double(f) * 0.8;
      const Eigen::Vector3d p_r =
          world_shift + Eigen::Vector3d(t * 1.1, 0.35 * std::sin(t), 0.2 * std::cos(0.7 * t));
      const Eigen::Vector3d p_l =
          p_r + Eigen::Vector3d(0.06, 0.015 * std::cos(t), -0.008 * std::sin(t));
      const Eigen::Quaterniond q_br(
          Eigen::AngleAxisd(0.25 * std::sin(0.5 * t), Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(0.10 * std::cos(0.6 * t), Eigen::Vector3d::UnitX()));
      const Eigen::Quaterniond dR(
          Eigen::AngleAxisd(0.025, Eigen::Vector3d(0.3, -0.2, 0.9).normalized()));
      const Eigen::Vector3d dt = p_l - p_r;
      const Eigen::Quaterniond q_r = q_br.conjugate();
      const uint32_t l = uint32_t(2 * f), r = uint32_t(2 * f + 1);
      RigFrame rf{l, r, 0.056, false, dR, dt};

      model.images[r].camera = 1;
      model.images[r].registered = true;
      model.images[r].pose.Set(q_r, -(q_r * p_r));
      const Pose pl_gt = PredictCompanionPose(model.images[r].pose, gt_rig, rf, false);
      model.images[l].camera = 0;
      model.images[l].registered = true;
      model.images[l].pose = pl_gt;

      // Roundtrip check on PredictCompanionPose for both directions.
      const Pose pr_back = PredictCompanionPose(pl_gt, gt_rig, rf, true);
      RequireNear(pr_back.Center(), model.images[r].pose.Center(), 1e-11,
                  "PredictCompanionPose roundtrip center mismatch");
      RequireNearScalar(pr_back.Rotation().angularDistance(model.images[r].pose.Rotation()), 0.0,
                        1e-11, "PredictCompanionPose roundtrip rotation mismatch");

      gt_centers[l] = pl_gt.Center();
      gt_centers[r] = model.images[r].pose.Center();
      nav[l] = gt_centers[l];
      nav[r] = gt_centers[r];
      frames.push_back(rf);
    }

    // Generate 3D points observed across R images (and L images except f=5, simulating a
    // disconnected cantilever on frame 5's L camera that is perturbed by -25 mm in Z and 0.15 deg).
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> ux(-2.0, 9.0), uy(-4.0, 4.0), uz(3.0, 9.0);
    for (int k = 0; k < 90; ++k) {
      ModelPoint pt;
      pt.xyz = world_shift + Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
      for (uint32_t i = 0; i < n_images; ++i) {
        if (i == 10)  // Leave frame 5 L disconnected from shared tracks to test RigLink pull directly
          continue;
        const Eigen::Vector3d v = model.images[i].pose.Apply(pt.xyz);
        if (v.z() <= 1.0)
          continue;
        const Eigen::Vector2d px = model.cameras[model.images[i].camera].Project(v);
        if (px.x() >= 200 && px.x() <= 3400 && px.y() >= 200 && px.y() <= 3400) {
          const uint32_t fid = uint32_t(model.images[i].pixels.size());
          model.images[i].pixels.push_back(px);
          model.images[i].points.push_back(model.points.size());
          pt.track.push_back({i, fid});
        }
      }
      if (pt.track.size() >= 3)
        model.points.push_back(std::move(pt));
      else
        for (const auto& o : pt.track)
          model.images[o.image].points.pop_back(), model.images[o.image].pixels.pop_back();
    }

    // Add frame-5 L's own local 2-view points projected from the TRUE pose before perturbing
    // frame-5 L's initial pose by -25 mm Z and +0.15 deg, AND inject 0.20 deg async rotation
    // jitter on frame 5's delta_rotation (so R_R != R_ext * R_L_tilde at convergence — under a
    // world-origin-dependent RigLink, ||world_shift|| ~ 280 m would create ~980 mm fake error!).
    for (int k = 0; k < 12; ++k) {
      const Eigen::Vector3d pw =
          world_shift + Eigen::Vector3d(3.5 + 0.3 * k, -1.0 + 0.2 * (k % 5), 4.5 + 0.2 * (k % 3));
      const Eigen::Vector3d v8 = model.images[8].pose.Apply(pw);
      const Eigen::Vector3d v10 = model.images[10].pose.Apply(pw);
      if (v8.z() <= 1.0 || v10.z() <= 1.0)
        continue;
      const uint32_t f8 = uint32_t(model.images[8].pixels.size());
      const uint32_t f10 = uint32_t(model.images[10].pixels.size());
      model.images[8].pixels.push_back(cam0.Project(v8));
      model.images[8].points.push_back(model.points.size());
      model.images[10].pixels.push_back(cam0.Project(v10));
      model.images[10].points.push_back(model.points.size());
      model.points.push_back({pw, {127, 127, 127}, 0.0, {{8, f8}, {10, f10}}});
    }
    const Eigen::Vector3d pert_c = gt_centers[10] + Eigen::Vector3d(0.0, 0.0, -0.025);
    const Eigen::Quaterniond pert_q =
        (Eigen::Quaterniond(Eigen::AngleAxisd(0.15 * Pi / 180.0, Eigen::Vector3d::UnitX())) *
         model.images[10].pose.Rotation())
            .normalized();
    model.images[10].pose.Set(pert_q, -(pert_q * pert_c));
    // Inject 0.20 deg rotation-only jitter into frame 5's async delta_rotation (drift-invariant
    // camera-L world displacement delta_translation = p_l5 - p_r5 stays invariant to world_shift).
    const Eigen::Quaterniond rot_jitter(
        Eigen::AngleAxisd(0.20 * Pi / 180.0, Eigen::Vector3d(0.6, -0.5, 0.62).normalized()));
    frames[5].delta_rotation = (frames[5].delta_rotation * rot_jitter).normalized();

    // Verify RigExtrinsic is strictly world-origin invariant.
    Pose solved_rig;
    Require(RigExtrinsic(model, frames, solved_rig), "RigExtrinsic failed at shifted origin");

    std::set<uint64_t> selected;
    for (uint64_t pid = 0; pid < model.points.size(); ++pid)
      selected.insert(pid);
    OptimizationOptions ba_opt;
    ba_opt.workers = 2;
    ba_opt.iterations = 80;
    ba_opt.function_tolerance = 1e-10;
    ba_opt.navigation = nav;
    ba_opt.selected_points = selected;
    ba_opt.frames = frames;
    const Json opt = Optimize(model, {cam0, cam1}, "fixed", ba_opt);
    Require(opt.at("converged").get<bool>(), "RigLink invariance BA did not converge");
    return std::tuple<Eigen::Vector3d, Eigen::Vector3d, Eigen::Vector3d>{
        solved_rig.Translation(),
        (model.images[10].pose.Center() - gt_centers[10]).eval(),
        (model.images[11].pose.Center() - gt_centers[11]).eval()};
  };

  const auto [rig_t0, err_l0, err_r0] = run_with_shift(Eigen::Vector3d::Zero());
  const auto [rig_t1, err_l1, err_r1] = run_with_shift(Eigen::Vector3d(120.0, -250.0, 45.0));
  RequireNear(rig_t0, rig_t1, 1e-10, "RigExtrinsic translation is not world-origin invariant");
  RequireNear(err_l0, Eigen::Vector3d::Zero(), 0.003,
              "RigLink failed to pull perturbed frame back at origin");
  RequireNear(err_l1, Eigen::Vector3d::Zero(), 0.003,
              "RigLink failed to pull perturbed frame back at shifted origin");
  RequireNear(err_l0, err_l1, 1e-5, "RigLink optimization is not world-origin invariant (L)");
  RequireNear(err_r0, err_r1, 1e-5, "RigLink optimization is not world-origin invariant (R)");
}

void TestShutterMergeSplitTracksRespectsConflictAndReprojGate() {
  const Camera cam0 = MakeFisheyeCamera(0);
  Reconstruction model;
  model.cameras = {cam0, cam0};
  model.images.resize(4);
  ShutterMotion motion;
  motion.axis = 1;
  motion.readout = {0.030, 0.030};
  motion.rotation.resize(4);
  motion.velocity.resize(4);

  for (uint32_t i = 0; i < 4; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    const Eigen::Vector3d c(double(i) * 0.6, 0.0, 0.0);
    const Eigen::Quaterniond q(Eigen::AngleAxisd(0.05 * double(i), Eigen::Vector3d::UnitY()));
    model.images[i].pose.Set(q, -(q * c));
    motion.rotation[i] = Eigen::Vector3d(0.005, -0.008, 0.002);
    motion.velocity[i] = Eigen::Vector3d(0.8, 0.0, 0.0);
  }

  auto proj_rs = [&](uint32_t img, const Eigen::Vector3d& pw) {
    const Eigen::Vector3d v_ref = model.images[img].pose.Apply(pw);
    Eigen::Vector2d px = cam0.Project(v_ref);
    for (int it = 0; it < 6; ++it)
      px = cam0.Project(motion.Apply(img, 0, motion.Fraction(cam0, px), v_ref));
    return px;
  };

  // Landmark 0 split into p0 (views 0,1) and p1 (views 2,3) -> must merge cleanly.
  const Eigen::Vector3d pw_good(0.9, -0.4, 4.5);
  // Distinct landmark 1 (p2 in views 0,1; p3 in views 2,3 at a DIFFERENT 3D location) -> must
  // NOT merge because cross-reprojection fails PreGatePx (9.0 px).
  const Eigen::Vector3d pw_bad_a(0.3, 0.7, 3.8);
  const Eigen::Vector3d pw_bad_b(1.4, 0.9, 5.2);
  // Conflicting landmark (p4 in views 0,1; p5 in views 1,2 sharing image 1 with different
  // feature!) -> must NOT merge because of image conflict.
  const Eigen::Vector3d pw_conf(0.8, 0.2, 5.0);
  // Near-miss landmark (p6 in views 0,1; p7 in views 2,3 displaced by ~7.5 px in Y plus +3 px
  // residual in view 3): passes PreGatePx (9.0 px) on pair (1,2), but fails VerifyGatePx (4.5 px)
  // across the full 4-view refit.
  const Eigen::Vector3d pw_near_a(-0.4, -0.5, 4.2);
  const Eigen::Vector3d pw_near_b(-0.4, -0.5 + 0.028, 4.2);

  auto add_pt = [&](const Eigen::Vector3d& xyz, const std::vector<uint32_t>& views,
                    const Eigen::Vector3d& jitter = Eigen::Vector3d::Zero()) {
    const uint64_t pid = model.points.size();
    ModelPoint mp;
    mp.xyz = xyz + jitter;
    for (uint32_t v : views) {
      const uint32_t fid = uint32_t(model.images[v].pixels.size());
      model.images[v].pixels.push_back(proj_rs(v, xyz));
      model.images[v].points.push_back(pid);
      mp.track.push_back({v, fid});
    }
    model.points.push_back(std::move(mp));
    return pid;
  };

  const uint64_t p0 = add_pt(pw_good, {0, 1}, Eigen::Vector3d(0.005, -0.003, 0.004));
  const uint64_t p1 = add_pt(pw_good, {2, 3}, Eigen::Vector3d(-0.004, 0.005, -0.003));
  const uint64_t p2 = add_pt(pw_bad_a, {0, 1});
  const uint64_t p3 = add_pt(pw_bad_b, {2, 3});
  const uint64_t p4 = add_pt(pw_conf, {0, 1});
  const uint64_t p5 = add_pt(pw_conf, {1, 2});
  const uint64_t p6 = add_pt(pw_near_a, {0, 1});
  const uint64_t p7 = add_pt(pw_near_b, {2, 3});
  model.images[3].pixels.back().y() += 3.0;
  // Confirm p6/p7 actually sits strictly between VerifyGatePx (4.5) and PreGatePx (9.0) on (1,2).
  const double cross_near_a = ShutterError(model, motion, {2, 3}, model.points[p6].xyz);
  const double cross_near_b = ShutterError(model, motion, {1, 4}, model.points[p7].xyz);
  Require(cross_near_a > 5.0 && cross_near_a < 9.0 && cross_near_b > 5.0 && cross_near_b < 9.0,
          "Expected near-miss pair cross-reprojection between 5 and 9 px");

  TempDirGuard tmp("shutter_merge");
  // Missing matches archive must fail loudly rather than silently returning 0 merges.
  bool threw_missing = false;
  try {
    (void)MergeShutterTracks(tmp.path, model, motion, 2);
  } catch (const std::runtime_error&) {
    threw_missing = true;
  }
  Require(threw_missing, "MergeShutterTracks must throw when cache/matches.bin is missing");

  fs::create_directories(tmp.path / "cache");
  {
    MatchArchiveWriter writer(MatchesPath(tmp.path));
    // Pair (1, 2): p0<->p1 (valid), p2<->p3 (>9 px), p4<->p5 (image 1 conflict), p6<->p7 (verify).
    MatchSet ms{1, 2, {{0, 0, 0.95f}, {1, 1, 0.90f}, {2, 2, 0.92f}, {4, 3, 0.88f}}};
    writer.Append(ms);
    writer.Flush();
  }

  // Also check workers<=0 clamping and multi-worker determinism.
  Reconstruction model_w0 = model;
  const Json report_w0 = MergeShutterTracks(tmp.path, model_w0, motion, 0);
  const Json report = MergeShutterTracks(tmp.path, model, motion, 4);
  Require(report.at("merged_points").get<size_t>() == 1 &&
              report_w0.at("merged_points").get<size_t>() == 1,
          "Expected exactly 1 duplicate point merged (for both workers=0 and workers=4)");
  Require(report.at("candidate_components").get<size_t>() == 2,
          "Expected 2 candidate components (p0/p1 accepted, p6/p7 rejected by VerifyGatePx)");
  Require(model.points[p0].track.size() == 4 && model.points[p1].track.empty(),
          "Valid split rolling-shutter track did not merge into winner point p0");
  Require(model.images[2].points[0] == p0 && model.images[3].points[0] == p0,
          "Merged image feature references were not updated to winner point p0");
  RequireNear(model.points[p0].xyz, pw_good, 1e-6, "Merged rolling-shutter 3D point drifted");
  RequireNear(model_w0.points[p0].xyz, model.points[p0].xyz, 1e-12,
              "MergeShutterTracks must be deterministic across worker counts");
  Require(model.points[p2].track.size() == 2 && model.points[p3].track.size() == 2,
          "False far-away match must not merge");
  Require(model.points[p4].track.size() == 2 && model.points[p5].track.size() == 2,
          "Image-conflicting tracks must not merge");
  Require(model.points[p6].track.size() == 2 && model.points[p7].track.size() == 2,
          "Near-miss pair failing VerifyGatePx (4.5 px) must not merge");
}

void TestStaticMasksRigOccluderUnitSobelScale() {
  using namespace static_masks_internal;
  constexpr int S = 160;
  constexpr int cx = 80, cy = 80, rad = 70;
  Image domain = Image::Create(S, S, 1, PixelType::U8, true);
  for (int y = 0; y < S; ++y)
    for (int x = 0; x < S; ++x)
      if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= rad * rad)
        domain.At<uint8_t>(y, x) = 255;

  auto run_fixture = [&](size_t frames_per_cam) {
    Scene scene;
    Reconstruction model;
    model.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
    const size_t n_images = frames_per_cam * 2;
    model.images.resize(n_images);
    std::function<fs::path(uint32_t)> dummy = [](uint32_t) { return fs::path{}; };
    Context ctx{scene, model, nullptr, dummy, dummy};
    ctx.centers.resize(n_images);
    ctx.photo_data.resize(n_images);
    for (int c = 0; c < 2; ++c) {
      ctx.photo_grids[c].width = S;
      ctx.photo_grids[c].height = S;
      ctx.photo_grids[c].domain = domain;
    }

    std::vector<uint32_t> written;
    written.reserve(n_images);
    for (size_t f = 0; f < frames_per_cam; ++f) {
      // Camera 0: persistent smooth ceiling luminance ramp (0.014/px unit slope, raw Sobel 0.112)
      // in top rim cap (y in [10, 22], ~2.5% of domain < RigMaxCompShare) plus zero-mean dynamic
      // texture below.
      const uint32_t id0 = uint32_t(f);
      model.images[id0].camera = 0;
      model.images[id0].registered = true;
      ctx.centers[id0] = Eigen::Vector3d(double(f) * 1.0, 0.0, 0.0);
      const float phase = float(2.0 * Pi * double(f) / double(frames_per_cam));
      Image lum0 = Image::Create(S, S, 1, PixelType::F32, false);
      for (int y = 0; y < S; ++y) {
        float* row = lum0.Row<float>(y);
        for (int x = 0; x < S; ++x) {
          if (y <= 22) {
            row[x] = 0.20f + 0.014f * float(std::max(0, y - 10));
          } else {
            row[x] = 0.368f + 0.20f * std::sin(0.23f * float(x) + phase) *
                                  std::cos(0.19f * float(y));
          }
        }
      }
      ctx.photo_data[id0].lum_srgb = std::move(lum0);
      ctx.photo_data[id0].static_mask = domain;
      written.push_back(id0);

      // Camera 1: dynamic background + real fixed dark rim occluder (left rim) + isolated interior
      // dark square (far from rim, must stay unmasked).
      const uint32_t id1 = uint32_t(frames_per_cam + f);
      model.images[id1].camera = 1;
      model.images[id1].registered = true;
      ctx.centers[id1] = Eigen::Vector3d(double(f) * 1.0, 5.0, 0.0);
      Image lum1 = Image::Create(S, S, 1, PixelType::F32, false);
      for (int y = 0; y < S; ++y) {
        float* row = lum1.Row<float>(y);
        for (int x = 0; x < S; ++x) {
          float v = 0.60f + 0.25f * std::sin(0.21f * float(x) + 1.29f * float(f)) *
                                std::cos(0.17f * float(y) - 1.07f * float(f));
          if (x >= 10 && x <= 28 && y >= 74 && y <= 86)
            v = 0.05f;
          if (x >= 76 && x <= 84 && y >= 76 && y <= 84)
            v = 0.05f;
          row[x] = v;
        }
      }
      ctx.photo_data[id1].lum_srgb = std::move(lum1);
      ctx.photo_data[id1].static_mask = domain;
      written.push_back(id1);
    }

    DetectFixedRigOccluders(ctx, written);
    return std::tuple<std::array<Image, 2>, std::array<double, 2>, std::array<size_t, 2>, Image>{
        std::move(ctx.rig_masks), ctx.rig_mask_share, ctx.rig_selected_frames,
        std::move(ctx.photo_data[frames_per_cam].static_mask)};
  };

  // 1) Normal 16-frame sequence: smooth ceiling ramp on cam 0 must produce 0 mask; sharp rim
  //    occluder on cam 1 must be detected while isolated interior patch stays unmasked.
  {
    const auto [rig_masks, rig_shares, selected, cam1_static] = run_fixture(16);
    Require(selected[0] == 16 && selected[1] == 16,
            "DetectFixedRigOccluders must select all 16 separated frames per camera");
    Require(rig_masks[0].Empty() && rig_shares[0] == 0.0,
            "Smooth 0.014/px ceiling luminance ramp must not trigger fixed rig occluder mask");
    Require(!rig_masks[1].Empty(),
            "Sharp fixed rim occluder must be detected on unit Sobel gradient scale");
    Require(rig_masks[1].At<uint8_t>(80, 20) == 255,
            "Rim occluder interior pixel must be masked");
    Require(rig_masks[1].At<uint8_t>(80, 80) == 0,
            "Isolated interior dark square detached from rim must not be masked");
    Require(rig_masks[1].At<uint8_t>(80, 120) == 0,
            "Dynamic background center pixel must not be masked");
    Require(rig_shares[1] > 0.005 && rig_shares[1] < 0.08,
            "Rim occluder mask share out of expected range");
    Require(cam1_static.At<uint8_t>(80, 20) == 0 && cam1_static.At<uint8_t>(80, 120) == 255,
            "DetectFixedRigOccluders must clear static_mask on rig pixels only");
  }

  // 2) Fewer than RigMinFrames (11 < 12): skip detection cleanly.
  {
    const auto [rig_masks, rig_shares, selected, _] = run_fixture(11);
    (void)_;
    Require(selected[0] == 0 && selected[1] == 0 && rig_masks[0].Empty() && rig_masks[1].Empty() &&
                rig_shares[0] == 0.0 && rig_shares[1] == 0.0,
            "DetectFixedRigOccluders must skip cameras with fewer than RigMinFrames");
  }

  // 3) StaticMaskRules exports unit-scale rig_min_grad_norm and rig_coh_eps.
  const Json rules = StaticMaskRules();
  Require(rules.contains("rig_coh_eps"), "StaticMaskRules must export rig_coh_eps");
}

void TestStaticMasksJudgeSpanShareAndRestoreDilation() {
  using namespace static_masks_internal;
  // 1) Resident pedestrian (ratio 0.246, span 120s out of 400s) must stay dynamic.
  Require(ClassifyStaticCandidate(167, 41, 120.0, 400.0, 3.0) == "dynamic",
          "25% flagged pedestrian must remain dynamic");
  // 2) High ratio (0.70) but only present during 25% of total observation time must stay dynamic.
  Require(ClassifyStaticCandidate(100, 70, 50.0, 200.0, 3.0) == "dynamic",
          "Short-span-share candidate must remain dynamic");
  // 3) True static poster/statue (>=65% ratio, >=40s span, >=60% time share, >=1.5m spread) -> static.
  Require(ClassifyStaticCandidate(100, 75, 180.0, 240.0, 3.0) == "static",
          "Persistent full-span static object must be classified static");
  // 4) Too few viewpoints -> few_views.
  Require(ClassifyStaticCandidate(6, 6, 180.0, 200.0, 3.0) == "few_views",
          "Candidate seen from fewer than MinSeen cells must be few_views");

  // 5) AdaptiveRestoreDilateRadius covers worst-case nearest floor-upsample shift on 4000x3000 -> 1024x768.
  const int r = AdaptiveRestoreDilateRadius(4000, 3000, 1024, 768);
  Require(r == 4, "4000x3000 / 1024x768 adaptive restore dilation radius must be 4 (9x9 rect)");
  // Reproduce the exact top-left 1px rim bug: full-res transient rectangle starting at (1, 1).
  constexpr int kW = 400, kH = 300, kGw = 102, kGh = 77;
  Image mask = Image::Create(kW, kH, 1, PixelType::U8, false);
  std::fill(mask.bytes.begin(), mask.bytes.end(), uint8_t(255));
  Image dom = mask;
  for (int y = 41; y < 120; ++y)
    for (int x = 41; x < 120; ++x)
      mask.At<uint8_t>(y, x) = 0;
  const Image down = SampleMaskPredicateNearest(mask, &dom, 0, true, kGw, kGh);
  Image up = Resize(down, kW, kH, ResizeMode::Nearest);
  const int rad = AdaptiveRestoreDilateRadius(kW, kH, kGw, kGh);
  up = Dilate(up, 2 * rad + 1, 2 * rad + 1, MorphShape::Rect);
  size_t leftover = 0;
  for (size_t i = 0; i < mask.bytes.size(); ++i)
    if (mask.bytes[i] == 0 && up.bytes[i] == 0)
      ++leftover;
  Require(leftover == 0, "Adaptive restore dilation must cover every top-left transient pixel");

  // 6) Rules export updated thresholds for cache invalidation.
  const Json rules = StaticMaskRules();
  RequireNearScalar(rules.at("flagged_share_minimum").get<double>(), 0.65, 1e-9,
                    "flagged_share_minimum must be 0.65");
  RequireNearScalar(rules.at("span_share_minimum").get<double>(), 0.60, 1e-9,
                    "span_share_minimum must be 0.60");
  Require(rules.at("restore_dilation").get<std::string>() == "adaptive_scale_ceil",
          "restore_dilation rule must be adaptive_scale_ceil");
}

void TestStaticMasksSkyBoundaryProtectsWhitePillarsAndRescuesWires() {
  using namespace static_masks_internal;
  // 1) BuildLasSkyGuard marks raw valid LAS with LasGuardValid, heals isolated 1-px interior
  //    pinholes for LasGuardInterior only, and rejects borders, isolated hits, and foliage.
  {
    Image depth = Image::Create(64, 64, 1, PixelType::F32, true);
    for (int y = 8; y < 28; ++y)
      for (int x = 8; x < 28; ++x)
        depth.At<float>(y, x) = 5.0f;
    depth.At<float>(18, 18) = 0.0f;  // isolated 1-px interior LAS scanline pinhole
    depth.At<float>(40, 12) = 5.0f;  // isolated 1-px return
    for (int y = 36; y < 56; ++y)
      for (int x = 36; x < 56; ++x)
        depth.At<float>(y, x) = (((x / 2) + (y / 2)) % 2 == 0) ? 3.0f : 8.0f;
    const Image guard = BuildLasSkyGuard(depth);
    Require(guard.At<uint8_t>(18, 18) == LasGuardInterior,
            "Isolated 1-px pinhole must heal LasGuardInterior while keeping raw LasGuardValid == 0");
    Require((guard.At<uint8_t>(16, 16) & (LasGuardValid | LasGuardInterior)) ==
                (LasGuardValid | LasGuardInterior),
            "Solid LAS block interior must set both LasGuardValid and LasGuardInterior");
    Require(guard.At<uint8_t>(8, 18) == LasGuardValid && guard.At<uint8_t>(9, 18) == LasGuardValid,
            "Outer 2 grid-px border of LAS block must set LasGuardValid only (not Interior)");
    Require(guard.At<uint8_t>(40, 12) == LasGuardValid,
            "Isolated 1-px LAS return must set LasGuardValid only");
    int foliage_interior = 0;
    for (int y = 36; y < 56; ++y)
      for (int x = 36; x < 56; ++x)
        if (guard.At<uint8_t>(y, x) & LasGuardInterior)
          ++foliage_interior;
    Require(foliage_interior == 0, "Depth-discontinuous foliage must never set LasGuardInterior");

    // Verify RescueLasInteriorSky: rescues 128->255 only where LasGuardInterior is set, leaves
    // LasGuardValid-only 128 pixels untouched, and never alters 0 ignore pixels.
    Image m = Image::Create(128, 128, 1, PixelType::U8, false);
    std::fill(m.bytes.begin(), m.bytes.end(), uint8_t(128));
    m.At<uint8_t>(36, 36) = 0;  // ignore pixel overlaid on LasGuardInterior
    const uint64_t rescued = RescueLasInteriorSky(guard, m);
    Require(rescued > 0, "RescueLasInteriorSky must rescue LasGuardInterior sky pixels");
    Require(m.At<uint8_t>(32, 32) == 255, "LasGuardInterior sky pixel must rescue to 255");
    Require(m.At<uint8_t>(36, 36) == 0, "RescueLasInteriorSky must never alter 0 ignore pixels");
    Require(m.At<uint8_t>(16, 36) == 128 && m.At<uint8_t>(80, 24) == 128,
            "LasGuardValid-only border and isolated LAS pixels must stay 128");
  }

  // 2) RefineOutdoorSkyBoundary:
  //    - Bright white concrete pillar (mask=255, no LAS) adjacent to bright white sky must NOT
  //      lose any pixel to 128 sky.
  //    - Thin dark wire (mask=128) in the sky edge band IS rescued back to 255.
  //    - Enclosed sky pore inside dark green foliage IS opened to 128 when valid LAS == 0, while
  //      an identical pore backed by raw LasGuardValid stays 255.
  {
    TempDirGuard tmp("static_masks_sky_boundary");
    constexpr int W = 400, H = 400;
    Image bgr = Image::Create(W, H, 3, PixelType::U8, false);
    Image mask = Image::Create(W, H, 1, PixelType::U8, false);
    Image guard = Image::Create(W, H, 1, PixelType::U8, true);
    for (int y = 0; y < H; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      uint8_t* mp = mask.Row<uint8_t>(y);
      for (int x = 0; x < W; ++x) {
        if (y < 220) {
          bp[3 * x] = 245;
          bp[3 * x + 1] = 245;
          bp[3 * x + 2] = 245;
          mp[x] = 128;
        } else {
          bp[3 * x] = 45;
          bp[3 * x + 1] = 50;
          bp[3 * x + 2] = 55;
          mp[x] = 255;
        }
      }
    }
    // Bright white concrete pillar [x=60..108, y=40..220), mask=255, zero LAS!
    for (int y = 40; y < 220; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      uint8_t* mp = mask.Row<uint8_t>(y);
      for (int x = 60; x < 108; ++x) {
        bp[3 * x] = 242;
        bp[3 * x + 1] = 243;
        bp[3 * x + 2] = 244;
        mp[x] = 255;
      }
    }
    // Thin dark wire inside sky edge band (dist_in <= r_in=9 from y=220), wrongly marked 128.
    for (int y = 213; y < 217; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      for (int x = 140; x < 220; ++x) {
        bp[3 * x] = 20;
        bp[3 * x + 1] = 20;
        bp[3 * x + 2] = 20;
      }
    }
    // Dark green foliage canopy [x=250..360, y=160..220), mask=255, with two 6x6 bright sky pores.
    for (int y = 160; y < 220; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      uint8_t* mp = mask.Row<uint8_t>(y);
      for (int x = 250; x < 360; ++x) {
        bp[3 * x] = 28;
        bp[3 * x + 1] = 58;
        bp[3 * x + 2] = 25;
        mp[x] = 255;
      }
    }
    // Pore 1 [x=274..280, y=164..170): strictly inside sky_outer \ sky_roi (dist_out = 4..10 <
    //        r_out = 14) with zero LAS -> tests expanded canopy_zone opening to 128.
    // Pore 2 [x=320..326, y=164..170): same outer zone but covered by raw LasGuardValid -> stays 255.
    for (int y = 164; y < 170; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      for (int x = 274; x < 280; ++x) {
        bp[3 * x] = 245;
        bp[3 * x + 1] = 245;
        bp[3 * x + 2] = 245;
      }
      for (int x = 320; x < 326; ++x) {
        bp[3 * x] = 245;
        bp[3 * x + 1] = 245;
        bp[3 * x + 2] = 245;
        guard.At<uint8_t>(y, x) = LasGuardValid;
      }
    }
    // Isolated 1-px LAS return inside flat white sky (e.g., stray hit on thin cable junction)
    // must NOT box-blur a 128->255 halo into surrounding empty white sky.
    guard.At<uint8_t>(215, 25) = LasGuardValid;
    const fs::path photo_path = tmp.path / "synthetic_sky.png";
    WriteImage(photo_path, bgr, 1);

    Scene scene;
    Exposure si;
    si.id = 0;
    si.camera = 0;
    si.name = "L/synthetic_sky.png";
    si.source = photo_path;
    scene.images.push_back(si);

    Reconstruction model;
    Camera cam;
    cam.label = "L";
    cam.width = W;
    cam.height = H;
    cam.params = {150.0, 150.0, 200.0, 200.0, 0.0, 0.0, 0.0, 0.0};
    model.cameras = {cam, cam};
    model.images.resize(1);
    model.images[0].camera = 0;
    model.images[0].registered = true;

    std::function<fs::path(uint32_t)> dummy = [](uint32_t) { return fs::path{}; };
    Context ctx{scene, model, nullptr, dummy, dummy};
    Image dom = Image::Create(W, H, 1, PixelType::U8, false);
    std::fill(dom.bytes.begin(), dom.bytes.end(), uint8_t(255));
    ctx.full_domains[0] = dom;
    ctx.full_domains[1] = dom;
    ctx.las_sky_guard.push_back(std::move(guard));

    ApplyCounts counts;
    RefineOutdoorSkyBoundary(ctx, 0, mask, counts);

    int pillar_eaten = 0;
    for (int y = 40; y < 220; ++y)
      for (int x = 60; x < 108; ++x)
        if (mask.At<uint8_t>(y, x) != 255)
          ++pillar_eaten;
    Require(pillar_eaten == 0,
            "Bright white concrete pillar next to white sky must lose 0 pixels to 128 sky");

    int wire_rescued = 0;
    for (int y = 213; y < 217; ++y)
      for (int x = 145; x < 215; ++x)
        if (mask.At<uint8_t>(y, x) == 255)
          ++wire_rescued;
    Require(wire_rescued > 100 && counts.sky_edge_to_static > 0,
            "Dark thin wire inside sky edge band must be rescued from 128 to 255");

    int pore1_sky = 0, pore2_sky = 0;
    for (int y = 164; y < 170; ++y) {
      for (int x = 274; x < 280; ++x)
        if (mask.At<uint8_t>(y, x) == 128)
          ++pore1_sky;
      for (int x = 320; x < 326; ++x)
        if (mask.At<uint8_t>(y, x) == 128)
          ++pore2_sky;
    }
    Require(pore1_sky == 36 && counts.sky_edge_to_sky >= 36,
            "Un-guarded canopy sky pore inside sky_outer \\ sky_roi must open to 128");
    Require(pore2_sky == 0,
            "LAS-guarded canopy pore (LasGuardValid) must never flip to 128");
    int flat_sky_halo = 0;
    for (int y = 210; y < 219; ++y)
      for (int x = 20; x < 31; ++x)
        if (mask.At<uint8_t>(y, x) != 128)
          ++flat_sky_halo;
    Require(flat_sky_halo == 0,
            "1-px raw LasGuardValid hit in flat white sky must not bleed a 128->255 halo");
  }

  // 2b) Half-res production path (max(W,H) = 2240 > 2200 -> use_half == true): verifies identical
  //     invariants through ColorHalf decode, half-res guided filter, simultaneous b!=0 && p!=0
  //     write-back inside sky_outer \ sky_roi, and full-res LasGuardValid locking.
  {
    TempDirGuard tmp("static_masks_sky_boundary_half");
    constexpr int W = 2240, H = 320;
    Image bgr = Image::Create(W, H, 3, PixelType::U8, false);
    Image mask = Image::Create(W, H, 1, PixelType::U8, false);
    Image guard = Image::Create(W / 2, H / 2, 1, PixelType::U8, true);
    for (int y = 0; y < H; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      uint8_t* mp = mask.Row<uint8_t>(y);
      for (int x = 0; x < W; ++x) {
        if (y < 180) {
          bp[3 * x] = 245;
          bp[3 * x + 1] = 245;
          bp[3 * x + 2] = 245;
          mp[x] = 128;
        } else {
          bp[3 * x] = 45;
          bp[3 * x + 1] = 50;
          bp[3 * x + 2] = 55;
          mp[x] = 255;
        }
      }
    }
    // Bright white concrete pillar [x=200..300, y=40..180), mask=255, zero LAS.
    for (int y = 40; y < 180; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      uint8_t* mp = mask.Row<uint8_t>(y);
      for (int x = 200; x < 300; ++x) {
        bp[3 * x] = 242;
        bp[3 * x + 1] = 243;
        bp[3 * x + 2] = 244;
        mp[x] = 255;
      }
    }
    // Dark wire inside half-res sky edge band (dist_in = 2..8 <= 2*r_in=10), marked 128.
    for (int y = 172; y < 178; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      for (int x = 500; x < 660; ++x) {
        bp[3 * x] = 20;
        bp[3 * x + 1] = 20;
        bp[3 * x + 2] = 20;
      }
    }
    // Dark green foliage [x=900..1200, y=100..180), mask=255, with two 8x8 bright pores inside
    // sky_outer \ sky_roi (dist_out = 4..12 full-res px < 2*r_out = 16).
    for (int y = 100; y < 180; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      uint8_t* mp = mask.Row<uint8_t>(y);
      for (int x = 900; x < 1200; ++x) {
        bp[3 * x] = 28;
        bp[3 * x + 1] = 58;
        bp[3 * x + 2] = 25;
        mp[x] = 255;
      }
    }
    for (int y = 104; y < 112; ++y) {
      uint8_t* bp = bgr.Row<uint8_t>(y);
      for (int x = 980; x < 988; ++x) {
        bp[3 * x] = 245;
        bp[3 * x + 1] = 245;
        bp[3 * x + 2] = 245;
      }
      for (int x = 1080; x < 1088; ++x) {
        bp[3 * x] = 245;
        bp[3 * x + 1] = 245;
        bp[3 * x + 2] = 245;
        guard.At<uint8_t>(y / 2, x / 2) = LasGuardValid;
      }
    }
    // Stray 1-px raw LAS hit in flat white sky.
    guard.At<uint8_t>(175 / 2, 1500 / 2) = LasGuardValid;

    const fs::path photo_path = tmp.path / "synthetic_sky_half.png";
    WriteImage(photo_path, bgr, 1);

    Scene scene;
    Exposure si;
    si.id = 0;
    si.camera = 0;
    si.name = "L/synthetic_sky_half.png";
    si.source = photo_path;
    scene.images.push_back(si);

    Reconstruction model;
    Camera cam;
    cam.label = "L";
    cam.width = W;
    cam.height = H;
    cam.params = {600.0, 600.0, 1120.0, 160.0, 0.0, 0.0, 0.0, 0.0};
    model.cameras = {cam, cam};
    model.images.resize(1);
    model.images[0].camera = 0;
    model.images[0].registered = true;

    std::function<fs::path(uint32_t)> dummy = [](uint32_t) { return fs::path{}; };
    Context ctx{scene, model, nullptr, dummy, dummy};
    Image dom = Image::Create(W, H, 1, PixelType::U8, false);
    std::fill(dom.bytes.begin(), dom.bytes.end(), uint8_t(255));
    ctx.full_domains[0] = dom;
    ctx.full_domains[1] = dom;
    ctx.las_sky_guard.push_back(std::move(guard));

    ApplyCounts counts;
    RefineOutdoorSkyBoundary(ctx, 0, mask, counts);

    int pillar_eaten = 0;
    for (int y = 40; y < 180; ++y)
      for (int x = 200; x < 300; ++x)
        if (mask.At<uint8_t>(y, x) != 255)
          ++pillar_eaten;
    Require(pillar_eaten == 0,
            "Half-res sky refinement must lose 0 white concrete pillar pixels to 128");

    int wire_rescued = 0;
    for (int y = 172; y < 178; ++y)
      for (int x = 510; x < 650; ++x)
        if (mask.At<uint8_t>(y, x) == 255)
          ++wire_rescued;
    Require(wire_rescued > 400 && counts.sky_edge_to_static > 0,
            "Half-res sky refinement must rescue dark wire from 128 to 255");

    int pore1_sky = 0, pore2_sky = 0;
    for (int y = 104; y < 112; ++y) {
      for (int x = 980; x < 988; ++x)
        if (mask.At<uint8_t>(y, x) == 128)
          ++pore1_sky;
      for (int x = 1080; x < 1088; ++x)
        if (mask.At<uint8_t>(y, x) == 128)
          ++pore2_sky;
    }
    Require(pore1_sky == 64 && counts.sky_edge_to_sky >= 64,
            "Half-res sky refinement must open un-guarded outer canopy pore (b!=0 && p!=0) to 128");
    Require(pore2_sky == 0,
            "Half-res sky refinement must keep LasGuardValid canopy pore at 255");

    int flat_sky_halo = 0;
    for (int y = 168; y < 179; ++y)
      for (int x = 1490; x < 1510; ++x)
        if (mask.At<uint8_t>(y, x) != 128)
          ++flat_sky_halo;
    Require(flat_sky_halo == 0,
            "Half-res sky refinement must not bleed 1-px raw LAS hit into flat white sky");
  }

  // 3) StaticMaskRules exports sky_edge_mode and sky_las_interior_rescue for cache invalidation.
  const Json rules = StaticMaskRules();
  Require(rules.at("sky_edge_mode").get<std::string>() == "rescue_static_and_canopy_pores_v2",
          "StaticMaskRules must export sky_edge_mode=rescue_static_and_canopy_pores_v2");
  Require(rules.at("sky_las_interior_rescue").get<bool>(),
          "StaticMaskRules must export sky_las_interior_rescue=true");
}

void TestDynamicLasFilterSyncMaskNearCamAndClockFallback() {
  const fs::path tmp = fs::temp_directory_path() / "geosunpre_test_dynamic_las_filter";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  Camera cam0;
  cam0.label = "L";
  cam0.width = 256;
  cam0.height = 256;
  cam0.params = {100.0, 100.0, 128.0, 128.0, 0.0, 0.0, 0.0, 0.0};
  Camera cam1 = cam0;
  cam1.label = "R";

  Scene scene;
  Reconstruction model;
  model.cameras = {cam0, cam1};
  constexpr int kWeek = 2447;
  const std::array<double, 4> times{100.0, 101.0, 102.0, 103.0};
  scene.images.resize(4);
  model.images.resize(4);
  for (uint32_t i = 0; i < 4; ++i) {
    scene.images[i].id = i;
    scene.images[i].camera = 0;
    scene.images[i].week = kWeek;
    scene.images[i].seconds = times[i];
    scene.images[i].name = "L/2447-" + std::to_string(int(times[i])) + "-000_" + std::to_string(i) + "-L.JPG";
    model.images[i].camera = 0;
    model.images[i].registered = true;
    // Frames 0..2 sit at (0, 0, 0) looking along +Z; frame 3 moves back to (0, 0, -2) (walking away
    // from start pose, so a static floor point at (0, 0.236, 0) scanned at t=103 is 0.236m from
    // frame 0..2's past camera center but 2.01m in front of frame 3).
    const Eigen::Vector3d cam_center = (i == 3) ? Eigen::Vector3d(0.0, 0.0, -2.0) : Eigen::Vector3d::Zero();
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -cam_center);
  }

  // Write valid circular domain masks (r <= 115 px); on frame 1 (t=101), put dynamic person box at center [112..144).
  // Put fixed rig mask on top rim [112..144, 20..40) on all frames.
  Image rig_mask = Image::Create(256, 256, 1, PixelType::U8, true);
  for (int y = 20; y < 40; ++y)
    for (int x = 112; x < 144; ++x)
      rig_mask.At<uint8_t>(y, x) = 255;
  WriteImage(tmp / "rig_mask_0.png", rig_mask, 1);

  for (uint32_t i = 0; i < 4; ++i) {
    Image m = Image::Create(256, 256, 1, PixelType::U8, true);
    for (int y = 0; y < 256; ++y) {
      for (int x = 0; x < 256; ++x) {
        const double r = std::hypot(x - 128.0, y - 128.0);
        if (r <= 115.0)
          m.At<uint8_t>(y, x) = 255;
        if (rig_mask.At<uint8_t>(y, x))
          m.At<uint8_t>(y, x) = 0;
      }
    }
    if (i == 1) {
      for (int y = 112; y < 144; ++y)
        for (int x = 112; x < 144; ++x)
          m.At<uint8_t>(y, x) = 0;
    }
    WriteImage(tmp / (std::to_string(i) + ".png"), m, 1);
  }

  // Helper to build a LasPoint in file coords (accounting for header.frame if converted).
  auto make_pt = [](const LasHeader& h, const Eigen::Vector3d& world, double gps_t) {
    Eigen::Vector3d file_xyz = world;
    if (h.converted)
      file_xyz = h.frame.rotation.conjugate() * ((world - h.frame.translation) / h.frame.scale);
    LasPoint p;
    for (int j = 0; j < 3; ++j)
      p.raw[j] = int32_t(std::llround((file_xyz[j] - h.origin[j]) / h.scale[j]));
    p.gps_time = gps_t;
    return p;
  };

  LasHeader h;
  h.format = 3;
  h.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
  h.origin = Eigen::Vector3d::Zero();
  h.converted = true;
  h.frame.scale = 1.0;
  h.frame.rotation = Eigen::Quaterniond::Identity();
  h.frame.translation = Eigen::Vector3d(100.0, -50.0, 20.0);

  // Points at t=101.1 (sync window catches frame 1 at t=101.0), cross-pass floor point at t=103.0,
  // plus NaN and out-of-window points near past camera (0, 0, 0):
  // [0] dynamic center (0, 0, 2.0) at t=101.1 -> inside frame 1 dynamic box -> DROP
  // [1] static right (1.0, 0, 2.0) at t=101.1 -> mask=255 -> KEEP
  // [2] rig direction (0, -2.5, 1.5) at t=101.1 -> inside rig_mask_0 -> unobservable -> KEEP
  // [3] simultaneous near-camera (0.15, 0, 0.15) at t=101.1 -> dist=0.21m < 0.30m to frame 1 -> DROP
  // [4] cross-pass floor point (0, 0.236, 0) at t=103.0 -> dist=0.236m < 0.30m to past frames 0..2,
  //     but 2.01m from simultaneous frame 3 (mask=255) -> MUST KEEP (regression guard against floor craters)
  // [5] NaN gps_time at (0, 0.236, 0) after clock lock -> MUST KEEP
  // [6] out-of-window gps_time=200.0 at (0, 0.236, 0) after clock lock -> MUST KEEP
  std::vector<LasPoint> chunk = {
      make_pt(h, {0.0, 0.0, 2.0}, 101.1),
      make_pt(h, {1.0, 0.0, 2.0}, 101.1),
      make_pt(h, {0.0, -2.5, 1.5}, 101.1),
      make_pt(h, {0.15, 0.0, 0.15}, 101.1),
      make_pt(h, {0.0, 0.236, 0.0}, 103.0),
      make_pt(h, {0.0, 0.236, 0.0}, std::numeric_limits<double>::quiet_NaN()),
      make_pt(h, {0.0, 0.236, 0.0}, 200.0),
  };

  {
    Require(DynamicLasFilter::kVersion == 2, "DynamicLasFilter::kVersion must be bumped to 2");
    DynamicLasFilter filter(scene, model, tmp, 0.0);
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, chunk, drop, 2);
    const auto st = filter.Stats();
    Require(st.enabled && st.synced_gps_time && st.clock_mode == "week_seconds",
            "DynamicLasFilter must detect week_seconds clock");
    Require(st.ToJson().at("version").get<int>() == DynamicLasFilter::kVersion,
            "DynamicLasFilterStats::ToJson must report current version");
    Require(drop.size() == 7 && drop[0] == 1 && drop[1] == 0 && drop[2] == 0 && drop[3] == 1 &&
                drop[4] == 0 && drop[5] == 0 && drop[6] == 0,
            "DynamicLasFilter must drop sync-dynamic & sync near-cam while preserving cross-pass, NaN, and out-of-window floor");
    Require(st.culled_sync_mask == 1 && st.culled_near_camera == 1,
            "DynamicLasFilter cull counters must match");
  }

  // Same-window multi-frame priority & maskless registered frame:
  // Frame 4 (t=105.0, at (0,0,-2), mask=255) sees (0.10,0,0.10) as static, while later frame 5
  // (t=105.2, at (0,0,0), NO mask PNG on disk -> empty tri_mask) is 0.14m < 0.30m away in the same
  // ±0.60s window. Near-camera must take priority over earlier frame's static confirmation, and
  // far points seen by the maskless frame must be preserved without error.
  {
    Scene multi_scene = scene;
    Reconstruction multi_model = model;
    multi_scene.images.resize(6);
    multi_model.images.resize(6);
    multi_scene.images[4] = scene.images[3];
    multi_scene.images[4].id = 4;
    multi_scene.images[4].camera = 1;
    multi_scene.images[4].seconds = 105.0;
    multi_model.images[4] = model.images[3];
    multi_model.images[4].camera = 1;
    // Write static mask for frame 4; intentionally omit mask file for frame 5.
    fs::copy_file(tmp / "3.png", tmp / "4.png", fs::copy_options::overwrite_existing);
    multi_scene.images[5] = scene.images[0];
    multi_scene.images[5].id = 5;
    multi_scene.images[5].camera = 0;
    multi_scene.images[5].seconds = 105.2;
    multi_model.images[5] = model.images[0];
    multi_model.images[5].camera = 0;

    std::vector<LasPoint> multi_chunk = {
        make_pt(h, {0.10, 0.0, 0.10}, 105.1),  // static in frame 4 (t=105.0), near maskless frame 5 (t=105.2) -> DROP
        make_pt(h, {1.0, 0.0, 2.0}, 105.1),    // static in frame 4, far from maskless frame 5 -> KEEP
    };
    DynamicLasFilter filter(multi_scene, multi_model, tmp, 0.0);
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, multi_chunk, drop, 2);
    const auto st = filter.Stats();
    Require(st.synced_gps_time && drop.size() == 2 && drop[0] == 1 && drop[1] == 0,
            "Same-window near-camera on maskless frame must override earlier static frame without dropping far points");
    Require(st.culled_near_camera == 1 && st.culled_sync_mask == 0,
            "Same-window near-camera hit must be counted under culled_near_camera");
  }

  // Adjusted Standard GPS time (week*604800 + seconds - 1e9).
  {
    const double adj_t = double(kWeek) * 604800.0 + 101.1 - 1e9;
    std::vector<LasPoint> adj_chunk = {
        make_pt(h, {0.0, 0.0, 2.0}, adj_t),
        make_pt(h, {1.0, 0.0, 2.0}, adj_t),
    };
    DynamicLasFilter filter(scene, model, tmp, 0.0);
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, adj_chunk, drop, 2);
    const auto st = filter.Stats();
    Require(st.synced_gps_time && st.clock_mode == "adjusted_gps",
            "DynamicLasFilter must auto-detect adjusted_gps clock");
    Require(drop[0] == 1 && drop[1] == 0, "Adjusted GPS dynamic point must be culled");
  }

  // Unsynced clock / format=2 without gps_time: must gracefully disable both sync-mask and near-cam
  // rules so static surfaces near low/close cameras are never carved without timestamp correspondence.
  {
    LasHeader h_no_time = h;
    h_no_time.format = 2;
    std::vector<LasPoint> nosync_chunk = {
        make_pt(h_no_time, {0.0, 0.0, 2.0}, 0.0),
        make_pt(h_no_time, {0.0, 0.236, 0.0}, 0.0),
    };
    DynamicLasFilter filter(scene, model, tmp, 0.0);
    std::vector<uint8_t> drop;
    filter.FilterChunk(h_no_time, nosync_chunk, drop, 2);
    const auto st = filter.Stats();
    Require(!st.synced_gps_time && st.clock_mode == "none",
            "Format-2 LAS without gps_time must disable sync filtering");
    Require(drop[0] == 0 && drop[1] == 0 && st.culled_near_camera == 0,
            "Unsynced LAS must not carve timeless near-camera holes into static surfaces");
  }

  // Lead-in chunk before exposures (0% overlap) followed by synced chunk must NOT permanently
  // disable sync-mask culling and must NOT carve timeless near-camera holes during lead-in;
  // also verify full_gps, unsynced format=3 (<10%), and rotated frame.
  {
    DynamicLasFilter filter(scene, model, tmp, 0.0);
    std::vector<LasPoint> lead_in = {
        make_pt(h, {0.0, 0.0, 2.0}, 10.0),
        make_pt(h, {0.0, 0.236, 0.0}, 12.0),
    };
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, lead_in, drop, 2);
    Require(!filter.Stats().synced_gps_time && drop[0] == 0 && drop[1] == 0,
            "Non-overlapping lead-in chunk must skip both sync-mask and near-cam without dropping static floor");

    std::vector<LasPoint> synced = {
        make_pt(h, {0.0, 0.0, 2.0}, 101.1),
        make_pt(h, {1.0, 0.0, 2.0}, 101.1),
    };
    filter.FilterChunk(h, synced, drop, 2);
    const auto st = filter.Stats();
    Require(st.synced_gps_time && st.clock_mode == "week_seconds",
            "DynamicLasFilter must recover and lock week_seconds on later overlapping chunk");
    Require(drop[0] == 1 && drop[1] == 0,
            "Dynamic point in post-lead-in chunk must be culled once clock locks");
  }
  {
    // full_gps + rotated header.frame (90 deg Z rotation: file (0,-1,2) -> world (1,0,2)).
    LasHeader h_rot = h;
    h_rot.converted = true;
    h_rot.frame.rotation = Eigen::Quaterniond(Eigen::AngleAxisd(Pi / 2.0, Eigen::Vector3d::UnitZ()));
    h_rot.frame.translation = Eigen::Vector3d::Zero();
    h_rot.frame.scale = 1.0;
    const double full_t = double(kWeek) * 604800.0 + 101.1;
    std::vector<LasPoint> full_chunk = {
        make_pt(h_rot, {0.0, 0.0, 2.0}, full_t),   // world (0, 0, 2) -> dynamic
        make_pt(h_rot, {0.0, -1.0, 2.0}, full_t),  // world (1, 0, 2) -> static
    };
    DynamicLasFilter filter(scene, model, tmp, 0.0);
    std::vector<uint8_t> drop;
    filter.FilterChunk(h_rot, full_chunk, drop, 2);
    const auto st = filter.Stats();
    Require(st.synced_gps_time && st.clock_mode == "full_gps",
            "DynamicLasFilter must auto-detect full_gps clock");
    Require(drop[0] == 1 && drop[1] == 0,
            "Rotated converted LAS frame dynamic point must be culled and static point kept");
  }
  {
    // format=3 with unsynced timestamps (<10% overlap) must stay disabled and preserve both far
    // points and static points near past cameras.
    std::vector<LasPoint> bad_time_chunk;
    for (int k = 0; k < 20; ++k)
      bad_time_chunk.push_back(make_pt(h, (k % 2 == 0) ? Eigen::Vector3d(0.0, 0.0, 2.0)
                                                       : Eigen::Vector3d(0.0, 0.236, 0.0),
                                       50000.0 + double(k)));
    DynamicLasFilter filter(scene, model, tmp, 0.0);
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, bad_time_chunk, drop, 2);
    const auto st = filter.Stats();
    Require(!st.synced_gps_time && st.clock_mode == "unsynced" && st.culled_near_camera == 0,
            "Unsynced format=3 timestamps (<10% overlap) must disable sync-mask and near-camera culling");
    for (uint8_t d : drop)
      Require(d == 0, "Unsynced format=3 chunk must not drop any points");
  }

  fs::remove_all(tmp, ec);
}

void TestSupervisionGpuSurfelPlaneSnap() {
  using namespace supervision_gpu;
  Require(MaxFootprint <= 0.031f && MaxSplat <= 3,
          "Surfel footprint constants must be tightened to MaxFootprint<=0.03 and MaxSplat<=3");

  ComputeStream stream;
  // Slab origin must be <= min point raw coordinates so CellOf(p) stays non-negative.
  const Vec3i origin{-10000, -10000, 0};
  const Vec3f scale{0.0001f, 0.0001f, 0.0001f};  // 0.1 mm resolution
  std::vector<Vec3i> pts;
  pts.reserve(40 * 40);
  // 40x40 planar grid at z = 0.60 m (spacing = 8 mm) with deterministic zero-mean +/-15 mm
  // normal range noise (uniform std = 8.66 mm <= PlaneRms 10 mm).
  uint32_t rng = 0x12345678u;
  auto next_unit = [&]() -> double {
    rng = rng * 1664525u + 1013904223u;
    return (double(rng >> 8) / double(1u << 24)) * 2.0 - 1.0;  // [-1, 1]
  };
  for (int iy = 0; iy < 40; ++iy) {
    for (int ix = 0; ix < 40; ++ix) {
      const double x = (double(ix) - 19.5) * 0.008;
      const double y = (double(iy) - 19.5) * 0.008;
      const double z = 0.60 + 0.015 * next_unit();
      pts.push_back(Vec3i{int(std::llround(x / scale.x)), int(std::llround(y / scale.y)),
                          int(std::llround(z / scale.z))});
    }
  }

  SurfelStats stats;
  const std::vector<Surfel> surfels =
      SlabSurfels(pts, pts.size(), origin, scale, stream.Handle(), stats);
  Require(stats.normals > 900, "Majority of noisy planar points should form valid planar surfels");

  const int w = 128, h = 128;
  Camera cam;
  cam.width = w;
  cam.height = h;
  cam.params = {360.0, 360.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<Vec3f> host_rays(size_t(w * h));
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const Eigen::Vector3d ray = cam.Ray(Eigen::Vector2d(double(x) + 0.5, double(y) + 0.5));
      host_rays[size_t(y * w + x)] = Vec3f{float(ray.x()), float(ray.y()), float(ray.z())};
    }
  }

  Projection proj{};
  proj.rotation[0] = 1.f;
  proj.rotation[4] = 1.f;
  proj.rotation[8] = 1.f;
  for (int k = 0; k < 8; ++k)
    proj.params[k] = float(cam.params[k]);
  proj.scales[0] = scale.x;
  proj.scales[1] = scale.y;
  proj.scales[2] = scale.z;
  proj.ref_raw[0] = 0;
  proj.ref_raw[1] = 0;
  proj.ref_raw[2] = 0;
  proj.max_q2 = float(MaxDepth * MaxDepth);

  DeviceBuffer d_pts(surfels.size() * sizeof(Surfel));
  DeviceBuffer d_cam(sizeof(Projection));
  DeviceBuffer d_rays(host_rays.size() * sizeof(Vec3f));
  DeviceBuffer d_packed(size_t(w * h) * sizeof(uint64_t));
  std::vector<uint64_t> init_packed(size_t(w * h), ~0ull);
  CopyH2DAsync(d_pts.data, surfels.data(), d_pts.bytes, stream.Handle());
  CopyH2DAsync(d_cam.data, &proj, d_cam.bytes, stream.Handle());
  CopyH2DAsync(d_rays.data, host_rays.data(), d_rays.bytes, stream.Handle());
  CopyH2DAsync(d_packed.data, init_packed.data(), d_packed.bytes, stream.Handle());

  ProjectNearestWithNormals(static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
                            static_cast<const Projection*>(d_cam.data),
                            static_cast<const Vec3f*>(d_rays.data),
                            static_cast<uint64_t*>(d_packed.data), w, h, stream.Handle());
  stream.Synchronize();

  std::vector<uint64_t> out_p(size_t(w * h));
  CopyD2HAsync(out_p.data(), d_packed.data, d_packed.bytes, stream.Handle());
  stream.Synchronize();

  // Compare projected ray distance against true plane ray distance (0.60 / ray.z) in center patch.
  std::vector<double> errs;
  for (int y = 44; y < 84; ++y) {
    for (int x = 44; x < 84; ++x) {
      const uint64_t pk = out_p[size_t(y * w + x)];
      if (pk == ~0ull)
        continue;
      const uint32_t bits = static_cast<uint32_t>(pk >> 32);
      float d = 0.f;
      std::memcpy(&d, &bits, sizeof(float));
      const float rz = host_rays[size_t(y * w + x)].z;
      const double true_d = 0.60 / double(rz);
      errs.push_back(double(d) - true_d);
    }
  }
  Require(errs.size() > 800, "Center patch should be densely covered by projected surfels");
  std::sort(errs.begin(), errs.end());
  const double med_err = errs[errs.size() / 2];
  Require(std::abs(med_err) < 0.005,
          "PCA-snapped planar surfels must eliminate close-range shallow bias (< 5 mm), got " +
              std::to_string(med_err));
}

void TestConnectedCleanLasDepthProtectsBackgroundFromSingleStray() {
  constexpr int W = 32, H = 32;
  Image allowed = Image::Create(W, H, 1, PixelType::U8, false);
  std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

  // Background wall at 10.0 m everywhere.
  Image las = Image::Create(W, H, 1, PixelType::F32, false);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      las.At<float>(y, x) = 10.0f;

  // 1) Single isolated stray pixel at (8, 8) with d = 2.0 m MUST NOT erode surrounding 5x5 wall.
  las.At<float>(8, 8) = 2.0f;

  // 2) Connected 3x3 foreground block at x in [20..22], y in [20..22] with d = 2.0 m
  //    MUST still erode background leak pixels in its 5x5 neighborhood (e.g. (19, 20), (23, 21)).
  for (int y = 20; y <= 22; ++y)
    for (int x = 20; x <= 22; ++x)
      las.At<float>(y, x) = 2.0f;

  const Image clean = CleanLasDepth(las, allowed);
  Require(!clean.Empty(), "CleanLasDepth must return valid F32 image");

  // Every wall pixel in the 5x5 neighborhood around the lone stray (8, 8) must remain 10.0 m.
  int wall_kept_around_stray = 0;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      if (dx == 0 && dy == 0)
        continue;
      const float d = clean.At<float>(8 + dy, 8 + dx);
      RequireNearScalar(d, 10.0, 1e-4,
                        "Single isolated stray pixel must not erode behind-wall background pixels");
      ++wall_kept_around_stray;
    }
  }
  Require(wall_kept_around_stray == 24, "All 24 surrounding wall pixels must be preserved");

  // Connected 3x3 foreground block keeps its own 2.0 m depth and erodes adjacent 10.0 m background.
  RequireNearScalar(clean.At<float>(21, 21), 2.0, 1e-4,
                    "Connected foreground block interior must keep 2.0 m depth");
  Require(clean.At<float>(20, 19) == 0.0f && clean.At<float>(21, 23) == 0.0f &&
              clean.At<float>(18, 21) == 0.0f,
          "Connected 3x3 foreground must erode 10.0 m background penetration within 5x5 radius");
}

void TestSparseVerifiedLasDepthAndDecoupledNormals() {
  auto encode_oct = [](Eigen::Vector3f n) -> uint32_t {
    n.normalize();
    const float s = std::abs(n.x()) + std::abs(n.y()) + std::abs(n.z());
    float x = n.x() / s, y = n.y() / s;
    if (n.z() < 0.f) {
      const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
      const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
      x = fx;
      y = fy;
    }
    const uint32_t u = uint32_t(std::lround((x * 0.5f + 0.5f) * 65534.f)) + 1u;
    const uint32_t v = uint32_t(std::lround((y * 0.5f + 0.5f) * 65534.f)) + 1u;
    return (u << 16) | v;
  };
  auto decode_normal_rgb = [](const uint8_t* rgb) -> Eigen::Vector3d {
    return {double(rgb[2]) / 127.5 - 1.0, double(rgb[1]) / 127.5 - 1.0,
            double(rgb[0]) / 127.5 - 1.0};
  };

  // Single-pass sparse verified LAS depth + decoupled normals + FuseLasNormals gating.
  Camera grid;
  grid.label = "R";
  grid.width = 96;
  grid.height = 96;
  grid.params = {120.0, 120.0, 48.0, 48.0, 0.0, 0.0, 0.0, 0.0};
  const MonocularLens lens = PlanMonocularLens(grid, grid, 64);
  Image allowed = Image::Create(96, 96, 1, PixelType::U8, false);
  std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

  MonocularEstimate est;
  est.normal = Image::Create(64, 64, 3, PixelType::F32, false);
  est.logd = Image::Create(64, 64, 1, PixelType::F32, true);
  est.sky = Image::Create(64, 64, 1, PixelType::F32, true);
  est.see_through = Image::Create(64, 64, 1, PixelType::F32, true);
  est.valid = Image::Create(64, 64, 1, PixelType::F32, false);
  est.log_scale = std::log(4.0f);  // raw 4.0 -> aligned scale a = 0.5 -> rough 2.0 m
  est.transform = {64, 0, 0, 64, 64, false};
  const Eigen::Vector3f nm_mono = Eigen::Vector3f(0.0f, 0.31f, -std::sqrt(1.0f - 0.31f * 0.31f));
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x) {
      est.valid.At<float>(y, x) = 1.0f;
      float* np = &est.normal.At<float>(y, x, 0);
      np[0] = nm_mono.x();
      np[1] = nm_mono.y();
      np[2] = nm_mono.z();
    }

  const uint32_t code_front = encode_oct({0.0f, 0.0f, -1.0f});
  const uint32_t code_ortho = encode_oct({1.0f, 0.0f, 0.0f});  // dot(nm_mono) == 0.0 < 0.50

  {
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    std::vector<uint32_t> las_codes(size_t(96 * 96), code_front);
    for (int y = 0; y < 96; ++y) {
      for (int x = 0; x < 96; ++x) {
        const size_t i = size_t(y * 96 + x);
        las_depth.At<float>(y, x) = 2.0f + 0.002f * float(x - 48);
        if (x >= 10 && x < 22 && y >= 10 && y < 22) {
          las_depth.At<float>(y, x) = 0.0f;
          las_codes[i] = 0u;
        } else if (x >= 30 && x < 42 && y >= 10 && y < 22) {
          las_depth.At<float>(y, x) = 2.0f;
          las_codes[i] = code_ortho;
        } else if (x >= 50 && x < 62 && y >= 10 && y < 22) {
          las_depth.At<float>(y, x) = 4.0f;
          las_codes[i] = code_front;
        } else if (x >= 70 && x < 82 && y >= 10 && y < 22) {
          las_depth.At<float>(y, x) = 0.8f;
          las_codes[i] = code_front;
        }
      }
    }

    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes);
    Require(res.min_distance > 1.8 && res.max_distance < 2.2,
            "Verified LAS bounds must reflect only surviving clean wall pixels");
    const float expected_clean = 2.0f + 0.002f * float(60 - 48);
    RequireNearScalar(res.verified_las_depth.At<float>(60, 60), expected_clean, 1e-5,
                      "Verified LAS pixel must preserve exact raw LAS distance without bilateral smoothing");
    Require(res.depth_u16.At<uint16_t>(60, 60) >= 1311,
            "Verified LAS pixel must have valid encoded depth_u16 >= 1311");
    const Eigen::Vector3d n_clean = decode_normal_rgb(&res.normal_rgb.At<uint8_t>(60, 60, 0));
    Require(n_clean.y() < 0.15,
            "Verified planar pixel normal must be fused toward LAS normal (y << 0.31), got y=" +
                std::to_string(n_clean.y()));

    Require(res.verified_las_depth.At<float>(16, 16) == 0.0f &&
                res.depth_u16.At<uint16_t>(16, 16) == 0,
            "LAS hole pixel must have zero depth_u16");
    const Eigen::Vector3d n_hole = decode_normal_rgb(&res.normal_rgb.At<uint8_t>(16, 16, 0));
    RequireNearScalar(n_hole.norm(), 1.0, 0.02, "LAS hole pixel must keep unit normal");
    RequireNearScalar(n_hole.y(), double(nm_mono.y()), 0.03,
                      "LAS hole pixel must stay pure monocular normal");

    for (const auto& pt : std::array<std::pair<int, int>, 3>{{{36, 16}, {56, 16}, {76, 16}}}) {
      Require(res.verified_las_depth.At<float>(pt.second, pt.first) == 0.0f &&
                  res.depth_u16.At<uint16_t>(pt.second, pt.first) == 0,
              "Rejected penetration/ghost/normal-conflict pixel must have depth_u16 == 0");
      const Eigen::Vector3d n_rej =
          decode_normal_rgb(&res.normal_rgb.At<uint8_t>(pt.second, pt.first, 0));
      RequireNearScalar(n_rej.norm(), 1.0, 0.02, "Rejected pixel must still keep unit normal");
      RequireNearScalar(n_rej.y(), double(nm_mono.y()), 0.03,
                        "FuseLasNormals must NOT fuse rejected LAS pixels into normal_rgb");
    }
  }

  // Case C1: Frame-level honest gate (< 256 verified pixels -> depth_u16 all 0, min=max=0, normals dense).
  {
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, true);
    std::vector<uint32_t> las_codes(size_t(96 * 96), 0u);
    for (int y = 40; y < 54; ++y)
      for (int x = 40; x < 54; ++x) {
        las_depth.At<float>(y, x) = 2.0f;
        las_codes[size_t(y * 96 + x)] = code_front;
      }
    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes);
    Require(res.min_distance == 0.0 && res.max_distance == 0.0,
            "Frame with < 256 verified LAS pixels must emit min_distance=0, max_distance=0");
    for (size_t i = 0; i < res.depth_u16.Pixels(); ++i)
      Require(res.depth_u16.Data<uint16_t>()[i] == 0,
              "Frame with < 256 verified LAS pixels must emit all-zero depth_u16");
    const Eigen::Vector3d n_c = decode_normal_rgb(&res.normal_rgb.At<uint8_t>(48, 48, 0));
    RequireNearScalar(n_c.norm(), 1.0, 0.02,
                      "Frame failing depth honest gate must still output dense normals");
  }

  // Case C2: Frame-level honest gate (verified / candidate < 25% -> depth_u16 all 0, min=max=0, normals dense).
  {
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, true);
    std::vector<uint32_t> las_codes(size_t(96 * 96), 0u);
    for (int y = 10; y < 30; ++y)
      for (int x = 10; x < 30; ++x) {
        las_depth.At<float>(y, x) = 2.0f;
        las_codes[size_t(y * 96 + x)] = code_front;
      }
    for (int y = 40; y < 80; ++y)
      for (int x = 40; x < 80; ++x) {
        las_depth.At<float>(y, x) = 2.0f;
        las_codes[size_t(y * 96 + x)] = code_ortho;
      }
    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes);
    Require(res.min_distance == 0.0 && res.max_distance == 0.0,
            "Frame with < 25% LAS verification pass rate must emit min_distance=0, max_distance=0");
    for (size_t i = 0; i < res.depth_u16.Pixels(); ++i)
      Require(res.depth_u16.Data<uint16_t>()[i] == 0,
              "Frame with < 25% LAS pass rate must emit all-zero depth_u16");
    const Eigen::Vector3d n_c = decode_normal_rgb(&res.normal_rgb.At<uint8_t>(20, 20, 0));
    RequireNearScalar(n_c.norm(), 1.0, 0.02,
                      "Frame failing pass-rate gate must still output dense normals");
  }

  // Case D: FuseLasNormals strong correction on 42-deg tilt even at log_r = -0.357 while keeping
  // glass penetration and orthogonal conflict strictly rejected.
  {
    const float tilt42 = 42.f * float(Pi) / 180.f;
    const Eigen::Vector3f nm_tilted(0.f, std::sin(tilt42), -std::cos(tilt42));
    MonocularEstimate tilted = est;
    tilted.normal = Image::Create(64, 64, 3, PixelType::F32, false);
    tilted.log_scale = std::log(2.0f);
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        float* np = &tilted.normal.At<float>(y, x, 0);
        np[0] = nm_tilted.x();
        np[1] = nm_tilted.y();
        np[2] = nm_tilted.z();
      }
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    std::vector<uint32_t> las_codes(size_t(96 * 96), code_front);
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x) {
        const size_t i = size_t(y * 96 + x);
        if (x >= 10 && x < 22 && y >= 10 && y < 22) {
          las_depth.At<float>(y, x) = 3.5f;  // glass penetration: log(+0.56) > 0.45
        } else if (x >= 28 && x < 40 && y >= 10 && y < 22) {
          las_depth.At<float>(y, x) = 2.0f;
          las_codes[i] = code_ortho;
        } else if (x >= 58) {
          las_depth.At<float>(y, x) = 1.40f;  // log(-0.357) inside [-0.55, +0.45]
        } else {
          las_depth.At<float>(y, x) = 2.0f;
        }
      }
    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, tilted, allowed, &las_depth, &las_codes);
    RequireNearScalar(double(res.verified_las_depth.At<float>(48, 76)), 1.40, 1e-4,
                      "Coplanar wall at log_r=-0.357 must pass verified_las");
    const Eigen::Vector3d n_drift = decode_normal_rgb(&res.normal_rgb.At<uint8_t>(48, 76, 0));
    const double ang_drift =
        std::acos(std::clamp(n_drift.normalized().dot(Eigen::Vector3d(0, 0, -1)), -1.0, 1.0)) *
        180.0 / Pi;
    Require(ang_drift < 6.0,
            "FuseLasNormals must strongly correct 42-deg tilt on verified coplanar wall at log_r=-0.357, got " +
                std::to_string(ang_drift));
    Require(res.verified_las_depth.At<float>(16, 16) == 0.0f &&
                res.verified_las_depth.At<float>(16, 34) == 0.0f,
            "Glass penetration and orthogonal conflict must remain strictly rejected");
  }
}

void TestMonocularSinglePassDecodeSkyInvalidSeparationAndLetterbox() {
  auto decode_normal_rgb = [](const uint8_t* rgb) -> Eigen::Vector3d {
    return {double(rgb[2]) / 127.5 - 1.0, double(rgb[1]) / 127.5 - 1.0,
            double(rgb[0]) / 127.5 - 1.0};
  };

  // 1) Review Focus #1: Strict separation of geo_sky (p_sky >= 0.5) vs geo_invalid (min(valid, 1-sky) < 0.5).
  {
    Camera grid;
    grid.label = "L";
    grid.width = 64;
    grid.height = 64;
    grid.params = {80.0, 80.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
    const MonocularLens lens = PlanMonocularLens(grid, grid, 64);
    Image allowed = Image::Create(64, 64, 1, PixelType::U8, false);
    std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

    MonocularEstimate est;
    est.normal = Image::Create(64, 64, 3, PixelType::F32, false);
    est.logd = Image::Create(64, 64, 1, PixelType::F32, true);
    est.sky = Image::Create(64, 64, 1, PixelType::F32, false);
    est.see_through = Image::Create(64, 64, 1, PixelType::F32, true);
    est.valid = Image::Create(64, 64, 1, PixelType::F32, false);
    est.log_scale = std::log(3.0f);
    est.transform = {64, 0, 0, 64, 64, false};
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        float* np = &est.normal.At<float>(y, x, 0);
        np[0] = 0.0f; np[1] = 0.0f; np[2] = -1.0f;
        if (y < 20) {
          // Open sky region.
          est.sky.At<float>(y, x) = 0.90f;
          est.valid.At<float>(y, x) = 0.90f;
        } else if (y < 40) {
          // Dark indoor ceiling: low valid, NOT sky!
          est.sky.At<float>(y, x) = 0.05f;
          est.valid.At<float>(y, x) = 0.20f;
        } else {
          // Valid wall (with a single NaN p_sky test pixel at (52, 40)).
          est.sky.At<float>(y, x) = (y == 52 && x == 40)
                                        ? std::numeric_limits<float>::quiet_NaN()
                                        : 0.05f;
          est.valid.At<float>(y, x) = 0.95f;
        }
      }

    const MonocularSsiResult res = EncodeSupervisionMaps(lens, est, allowed, nullptr, nullptr, true);
    Require(res.geo_sky.At<uint8_t>(10, 32) == 255 && res.geo_invalid.At<uint8_t>(10, 32) == 255,
            "Sky pixel must set both geo_sky=255 and geo_invalid=255");
    Require(res.geo_sky.At<uint8_t>(30, 32) == 0 && res.geo_invalid.At<uint8_t>(30, 32) == 255,
            "Low-valid non-sky indoor ceiling must set geo_sky=0 and geo_invalid=255");
    Require(res.geo_sky.At<uint8_t>(52, 32) == 0 && res.geo_invalid.At<uint8_t>(52, 32) == 0,
            "Valid wall must set geo_sky=0 and geo_invalid=0");
    Require(res.geo_sky.At<uint8_t>(52, 40) == 0 && res.geo_invalid.At<uint8_t>(52, 40) == 255 &&
                res.metric_depth.At<float>(52, 40) == 0.0f,
            "NaN p_sky with finite p_valid must be marked geo_invalid=255 with zero metric_depth");
    RequireNearScalar(res.metric_depth.At<float>(52, 32), 3.0, 1e-4,
                      "Valid wall must decode raw exp(log_scale) = 3.0 m");
    Require(res.metric_depth.At<float>(30, 32) == 0.0f,
            "geo_invalid ceiling pixel must have zero metric_depth");

    // Early contract check in ResolveSupervisionModels: reject legacy 4-output MoGe manifest.
    TempDirGuard tmp("resolve_supervision_contract");
    const fs::path legacy_dir = tmp.path / "legacy";
    const fs::path valid_dir = tmp.path / "valid";
    fs::create_directories(legacy_dir);
    fs::create_directories(valid_dir);
    WriteJson(legacy_dir / "manifest.json",
              {{"geometry_size", 560},
               {"models",
                {{"geometry",
                  {{"outputs", {"points", "normal", "mask", "metric_scale"}}}}}}});
    WriteJson(valid_dir / "manifest.json",
              {{"geometry_size", 1008},
               {"models",
                {{"geometry",
                  {{"outputs", {"normal", "logd", "sky", "see_through", "valid", "log_scale"}}}}}}});
    SupervisionOptions opts_legacy;
    opts_legacy.enabled = true;
    bool rejected = false;
    try {
      ResolveSupervisionModels(opts_legacy, legacy_dir);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Require(rejected, "ResolveSupervisionModels must fail fast on legacy 4-output geometry manifest");
    SupervisionOptions opts_valid;
    opts_valid.enabled = true;
    ResolveSupervisionModels(opts_valid, valid_dir);
    Require(opts_valid.geometry_models == valid_dir,
            "ResolveSupervisionModels must accept valid 6-output geometry manifest");
  }

  // 2) Review Focus #2: Letterboxed SquareInputTransform ignores poison padding in median_logd and uncrop.
  {
    Camera wide_grid;
    wide_grid.label = "L";
    wide_grid.width = 64;
    wide_grid.height = 32;
    wide_grid.params = {80.0, 80.0, 32.0, 16.0, 0.0, 0.0, 0.0, 0.0};
    const MonocularLens lens = PlanMonocularLens(wide_grid, wide_grid, 64);
    Image allowed = Image::Create(64, 32, 1, PixelType::U8, false);
    std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

    MonocularEstimate est;
    est.normal = Image::Create(64, 64, 3, PixelType::F32, false);
    est.logd = Image::Create(64, 64, 1, PixelType::F32, false);
    est.sky = Image::Create(64, 64, 1, PixelType::F32, false);
    est.see_through = Image::Create(64, 64, 1, PixelType::F32, true);
    est.valid = Image::Create(64, 64, 1, PixelType::F32, false);
    est.log_scale = std::log(4.0f);
    est.transform = {64, 0, 16, 64, 32, true};
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        const bool in_content = (y >= 16 && y < 48);
        est.logd.At<float>(y, x) = in_content ? 2.0f : 100.0f;
        est.sky.At<float>(y, x) = in_content ? 0.0f : 1.0f;
        est.valid.At<float>(y, x) = 1.0f;
        float* np = &est.normal.At<float>(y, x, 0);
        if (in_content) {
          np[0] = 0.0f; np[1] = 0.0f; np[2] = -1.0f;
        } else {
          np[0] = 1.0f; np[1] = 0.0f; np[2] = 0.0f;
        }
      }
    const MonocularSsiResult res = EncodeSupervisionMaps(lens, est, allowed, nullptr, nullptr, true);
    RequireNearScalar(res.median_logd, 2.0, 1e-5,
                      "Letterbox padding logd=100 must be excluded from median_logd");
    for (int y : {0, 15, 31}) {
      Require(res.geo_sky.At<uint8_t>(y, 32) == 0 && res.geo_invalid.At<uint8_t>(y, 32) == 0,
              "Letterbox padding sky=1 must not bleed into content edges");
      RequireNearScalar(res.metric_depth.At<float>(y, 32), 4.0, 1e-4,
                        "Letterbox uncrop must decode exact 4.0 m depth at top/bottom rows");
      const Eigen::Vector3d n = decode_normal_rgb(&res.normal_rgb.At<uint8_t>(y, 32, 0));
      Require(n.z() < -0.95, "Letterbox padding normal=(1,0,0) must not bleed into content");
    }
  }

  // 3) Review Focus #4: Scale bounds [0.20, 4.0] accept dark culvert a=0.25 and reject a=0.15 / a=5.0.
  {
    Camera grid;
    grid.label = "R";
    grid.width = 64;
    grid.height = 64;
    grid.params = {80.0, 80.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
    const MonocularLens lens = PlanMonocularLens(grid, grid, 64);
    Image allowed = Image::Create(64, 64, 1, PixelType::U8, false);
    std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

    MonocularEstimate est;
    est.normal = Image::Create(64, 64, 3, PixelType::F32, false);
    est.logd = Image::Create(64, 64, 1, PixelType::F32, true);
    est.sky = Image::Create(64, 64, 1, PixelType::F32, true);
    est.see_through = Image::Create(64, 64, 1, PixelType::F32, true);
    est.valid = Image::Create(64, 64, 1, PixelType::F32, false);
    est.log_scale = std::log(4.0f);  // raw_dist = 4.0 m
    est.transform = {64, 0, 0, 64, 64, false};
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        est.valid.At<float>(y, x) = 1.0f;
        float* np = &est.normal.At<float>(y, x, 0);
        np[0] = 0.0f; np[1] = 0.0f; np[2] = -1.0f;
      }

    auto run_with_las = [&](float las_m) {
      Image las = Image::Create(64, 64, 1, PixelType::F32, false);
      for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x)
          las.At<float>(y, x) = las_m;
      return EncodeSupervisionMaps(lens, est, allowed, &las, nullptr, true);
    };

    const MonocularSsiResult ok_dark = run_with_las(1.0f);   // a = 0.25 in [0.20, 4.0]
    Require(ok_dark.las_aligned && std::abs(ok_dark.aligned_scale - 0.25) < 1e-4 &&
                ok_dark.verified_las_depth.At<float>(32, 32) > 0.9f,
            "Dark culvert scale a=0.25 must align cleanly under [0.20, 4.0]");

    const MonocularSsiResult low_bad = run_with_las(0.6f);   // a = 0.15 < 0.20
    Require(!low_bad.las_aligned && low_bad.verified_las_depth.At<float>(32, 32) == 0.0f,
            "Scale a=0.15 < 0.20 must reject LAS alignment with zero verified depth");

    const MonocularSsiResult high_bad = run_with_las(20.0f); // a = 5.0 > 4.0
    Require(!high_bad.las_aligned && high_bad.verified_las_depth.At<float>(32, 32) == 0.0f,
            "Scale a=5.0 > 4.0 must reject LAS alignment with zero verified depth");

    // Sparse valid non-sky fallback (< 64 pixels valid non-sky still computes finite median without NaN).
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        est.sky.At<float>(y, x) = (y < 4 && x < 4) ? 0.0f : 0.95f;  // only 16 valid non-sky px
        est.logd.At<float>(y, x) = 1.5f;
      }
    const MonocularSsiResult sparse = EncodeSupervisionMaps(lens, est, allowed, nullptr, nullptr, true);
    Require(std::isfinite(sparse.median_logd) && std::abs(sparse.median_logd - 1.5) < 1e-4,
            "Fallback median with < 64 valid non-sky pixels must stay finite");
  }
}

void TestCountsAllowsDecoupledSparseDepthAndDenseNormals() {
  TempDirGuard tmp("check_supervision_decoupled");
  Camera cam;
  cam.label = "L";
  cam.width = 64;
  cam.height = 64;
  cam.params = {80.0, 80.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};

  Reconstruction model;
  model.cameras = {cam, cam};
  model.images.resize(2);
  for (uint32_t i = 0; i < 2; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
  }

  const fs::path depth_dir = tmp.path / kBundleDepthDir;
  const fs::path norm_dir = tmp.path / kBundleNormalDir;
  fs::create_directories(depth_dir);
  fs::create_directories(norm_dir);

  auto write_pair = [&](const std::string& name, const Image& d, const Image& n) {
    WriteImage(depth_dir / (name + ".png"), d, 1);
    WriteImage(norm_dir / (name + ".png"), n, 1);
  };

  Image d0 = Image::Create(64, 64, 1, PixelType::U16, true);
  Image d1 = Image::Create(64, 64, 1, PixelType::U16, true);  // 0 depth pixels on frame 1!
  Image n_valid = Image::Create(64, 64, 3, PixelType::U8, true);
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x) {
      if (y < 16)
        d0.At<uint16_t>(y, x) = 20000;  // 1024 sparse depth pixels
      uint8_t* rgb = &n_valid.At<uint8_t>(y, x, 0);
      rgb[0] = 0;    // n_z = -1
      rgb[1] = 128;  // n_y = 0
      rgb[2] = 128;  // n_x = 0
    }
  write_pair("img0.jpg", d0, n_valid);
  write_pair("img1.jpg", d1, n_valid);

  Json photos = Json::array({
      {{"image_index", 0}, {"name", "img0.jpg"}, {"camera", 0}},
      {{"image_index", 1}, {"name", "img1.jpg"}, {"camera", 0}},
  });
#ifdef GEOSUN_DELIVERY_MODE
  const std::string kSupSrc = "p_ssi";
  const std::string kDepSrc = "p_depth_v2";
  const std::string kNrmSrc = "p_norm";
#else
  const std::string kSupSrc = "ssnet_ssi";
  const std::string kDepSrc = "las_verified_sparse";
  const std::string kNrmSrc = "ssnet_normals";
#endif
  auto make_summary = [&](uint64_t d0_cnt, uint64_t d1_cnt, uint64_t n0_cnt, uint64_t n1_cnt) {
    return Json{
        {"source", kSupSrc},
        {"depth_source", kDepSrc},
        {"normal_source", kNrmSrc},
        {"depth_type", "ray_distance"},
        {"depth_format", "uint16_png_ssi"},
        {"normal_format", "rgb8_png"},
        {"normal_frame", "opencv_camera"},
        {"request", {{"max_size", 64}}},
        {"depth_pixels", d0_cnt + d1_cnt},
        {"normal_pixels", n0_cnt + n1_cnt},
        {"images",
         Json::array({
             {{"image_index", 0},
              {"name", "img0.jpg"},
              {"width", 64},
              {"height", 64},
              {"depth_size", fs::file_size(depth_dir / "img0.jpg.png")},
              {"normal_size", fs::file_size(norm_dir / "img0.jpg.png")},
              {"depth_pixels", d0_cnt},
              {"normal_pixels", n0_cnt}},
             {{"image_index", 1},
              {"name", "img1.jpg"},
              {"width", 64},
              {"height", 64},
              {"depth_size", fs::file_size(depth_dir / "img1.jpg.png")},
              {"normal_size", fs::file_size(norm_dir / "img1.jpg.png")},
              {"depth_pixels", d1_cnt},
              {"normal_pixels", n1_cnt}},
         })},
    };
  };

  // 1) Decoupled normal_pixels (4096) > depth_pixels (1024 and 0) must PASS CheckSupervision.
  CheckSupervision(tmp.path, model, photos, make_summary(1024, 0, 4096, 4096));

  // 2) Depth code in [1, 1310] must still THROW.
  Image d_bad = d0;
  d_bad.At<uint16_t>(0, 0) = 500;
  write_pair("img0.jpg", d_bad, n_valid);
  bool threw_bad_depth = false;
  try {
    CheckSupervision(tmp.path, model, photos, make_summary(1024, 0, 4096, 4096));
  } catch (const std::runtime_error&) {
    threw_bad_depth = true;
  }
  Require(threw_bad_depth, "CheckSupervision must reject depth code in [1, 1310]");
  write_pair("img0.jpg", d0, n_valid);

  // 3) Non-unit normal must still THROW even where depth == 0.
  Image n_bad = n_valid;
  n_bad.At<uint8_t>(40, 40, 0) = 220;
  n_bad.At<uint8_t>(40, 40, 1) = 220;
  n_bad.At<uint8_t>(40, 40, 2) = 220;
  write_pair("img0.jpg", d0, n_bad);
  bool threw_bad_norm = false;
  try {
    CheckSupervision(tmp.path, model, photos, make_summary(1024, 0, 4096, 4096));
  } catch (const std::runtime_error&) {
    threw_bad_norm = true;
  }
  Require(threw_bad_norm, "CheckSupervision must still reject non-unit normals on zero-depth pixels");
}

void TestSurfelStrayPointsSkipProjection() {
  using namespace supervision_gpu;
  ComputeStream stream;
  const Vec3i origin{-10000, -10000, 0};
  const Vec3f scale{0.0001f, 0.0001f, 0.0001f};
  auto to_raw = [&](double x, double y, double z) -> Vec3i {
    return Vec3i{int(std::llround(x / scale.x)), int(std::llround(y / scale.y)),
                 int(std::llround(z / scale.z))};
  };

  std::vector<Vec3i> pts;
  // 1) Dense planar wall at z = 5.0 m (spacing = 8 mm -> surface spacing ~18 mm).
  for (int iy = -18; iy <= 18; ++iy) {
    for (int ix = -18; ix <= 18; ++ix) {
      pts.push_back(to_raw(ix * 0.008, iy * 0.008, 5.0));
    }
  }
  // 2) Dense non-planar 1D wire/pole at (0.35, 0.0, 5.0): >= 16 close neighbors, 1D linear
  //    (values[1] < 0.05 * values[2]) so it keeps normal == 0, radius == 0.f and MUST still project.
  for (int k = -12; k <= 12; ++k) {
    pts.push_back(to_raw(0.35, k * 0.004, 5.0));
  }
  // 3) Isolated stray floating point at z = 1.5 m directly on center ray (found == 1 < MinNeighbours).
  const Vec3i isolated_stray = to_raw(0.0, 0.0, 1.5);
  pts.push_back(isolated_stray);
  // 4) Near-wall stray return hanging 4.5 cm ahead of the dense wall (found == 16, spacing > 2*surface).
  const Vec3i near_stray = to_raw(0.04, 0.0, 4.955);
  pts.push_back(near_stray);

  SurfelStats stats;
  const std::vector<Surfel> surfels =
      SlabSurfels(pts, pts.size(), origin, scale, stream.Handle(), stats);

  bool saw_isolated = false;
  bool saw_near_stray = false;
  int nonplanar_zero_radius = 0;
  for (const auto& s : surfels) {
    if (s.raw.x == isolated_stray.x && s.raw.y == isolated_stray.y && s.raw.z == isolated_stray.z) {
      saw_isolated = true;
      Require(s.radius < 0.f,
              "Isolated stray point (found < MinNeighbours) must have radius < 0.f, got " +
                  std::to_string(s.radius));
    } else if (s.raw.x == near_stray.x && s.raw.y == near_stray.y && s.raw.z == near_stray.z) {
      saw_near_stray = true;
      Require(s.radius < 0.f,
              "Near-wall stray point (spacing > StraySpacing*surface) must have radius < 0.f, got " +
                  std::to_string(s.radius));
    } else if (s.raw.x >= 3200 && s.normal == 0u && s.radius == 0.f) {
      ++nonplanar_zero_radius;
    }
  }
  Require(saw_isolated && saw_near_stray, "Both stray points must appear in SlabSurfels output");
  Require(nonplanar_zero_radius >= 20,
          "Dense non-planar cluster must retain normal==0 and radius==0.f, got " +
              std::to_string(nonplanar_zero_radius));

  const int w = 128, h = 128;
  Camera cam;
  cam.width = w;
  cam.height = h;
  cam.params = {360.0, 360.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<Vec3f> host_rays(size_t(w * h));
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const Eigen::Vector3d ray = cam.Ray(Eigen::Vector2d(double(x) + 0.5, double(y) + 0.5));
      host_rays[size_t(y * w + x)] = Vec3f{float(ray.x()), float(ray.y()), float(ray.z())};
    }
  }

  Projection proj{};
  proj.rotation[0] = 1.f;
  proj.rotation[4] = 1.f;
  proj.rotation[8] = 1.f;
  for (int k = 0; k < 8; ++k)
    proj.params[k] = float(cam.params[k]);
  proj.scales[0] = scale.x;
  proj.scales[1] = scale.y;
  proj.scales[2] = scale.z;
  proj.max_q2 = float(MaxDepth * MaxDepth);

  DeviceBuffer d_pts(surfels.size() * sizeof(Surfel));
  DeviceBuffer d_cam(sizeof(Projection));
  DeviceBuffer d_rays(host_rays.size() * sizeof(Vec3f));
  DeviceBuffer d_packed(size_t(w * h) * sizeof(uint64_t));
  std::vector<uint64_t> init_packed(size_t(w * h), ~0ull);
  CopyH2DAsync(d_pts.data, surfels.data(), d_pts.bytes, stream.Handle());
  CopyH2DAsync(d_cam.data, &proj, d_cam.bytes, stream.Handle());
  CopyH2DAsync(d_rays.data, host_rays.data(), d_rays.bytes, stream.Handle());
  CopyH2DAsync(d_packed.data, init_packed.data(), d_packed.bytes, stream.Handle());

  ProjectNearestWithNormals(static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
                            static_cast<const Projection*>(d_cam.data),
                            static_cast<const Vec3f*>(d_rays.data),
                            static_cast<uint64_t*>(d_packed.data), w, h, stream.Handle());
  stream.Synchronize();

  std::vector<uint64_t> out_p(size_t(w * h));
  CopyD2HAsync(out_p.data(), d_packed.data, d_packed.bytes, stream.Handle());
  stream.Synchronize();

  auto unpack_depth = [&](int x, int y) -> float {
    const uint64_t pk = out_p[size_t(y * w + x)];
    if (pk == ~0ull)
      return 0.f;
    const uint32_t bits = static_cast<uint32_t>(pk >> 32);
    float d = 0.f;
    std::memcpy(&d, &bits, sizeof(float));
    return d;
  };
  // Center pixel (64, 64) must read wall depth ~5.0 m, NOT 1.5 m isolated stray point.
  const float center_d = unpack_depth(64, 64);
  RequireNearScalar(center_d, 5.0, 0.02,
                    "Center pixel must see 5.0 m wall instead of 1.5 m isolated stray point");
  // Near-wall stray projection pixel (u = 360 * atan2(0.04, 4.955) + 64 ~= 66.9 -> x=66, y=64)
  // must read wall depth ~5.0 m, NOT 4.955 m.
  const float near_d = unpack_depth(66, 64);
  Require(near_d > 4.985f && near_d < 5.02f,
          "Near-wall stray pixel must read 5.0 m wall, got " + std::to_string(near_d));
  // Dense non-planar cluster at x=0.35, z=5.0 -> u = 360 * atan2(0.35, 5.0) + 64 ~= 89.2 -> x=89, y=64.
  int cluster_hits = 0;
  for (int y = 62; y <= 66; ++y)
    for (int x = 87; x <= 91; ++x)
      if (unpack_depth(x, y) > 4.9f && unpack_depth(x, y) < 5.1f)
        ++cluster_hits;
  Require(cluster_hits >= 1, "Dense non-planar cluster (radius==0.f) must still project into depth");
}

void TestSupervisionGpuSubpixelSurfelNormalAndDepth() {
  using namespace supervision_gpu;
  ComputeStream stream;
  auto encode_oct = [](const Eigen::Vector3f& n_in) -> unsigned {
    const Eigen::Vector3f n = n_in.normalized();
    const float s = std::abs(n.x()) + std::abs(n.y()) + std::abs(n.z());
    float x = n.x() / s, y = n.y() / s;
    if (n.z() < 0.f) {
      const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
      const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
      x = fx;
      y = fy;
    }
    const unsigned u = unsigned(std::lrintf((x * .5f + .5f) * 65534.f)) + 1u;
    const unsigned v = unsigned(std::lrintf((y * .5f + .5f) * 65534.f)) + 1u;
    return (u << 16) | v;
  };
  auto decode_oct = [](uint32_t code) -> Eigen::Vector3f {
    if (code == 0u)
      return Eigen::Vector3f::Zero();
    float x = float((code >> 16) - 1u) / 65534.f * 2.f - 1.f;
    float y = float((code & 65535u) - 1u) / 65534.f * 2.f - 1.f;
    const float z = 1.f - std::abs(x) - std::abs(y);
    if (z < 0.f) {
      const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
      const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
      x = fx;
      y = fy;
    }
    return Eigen::Vector3f(x, y, z).normalized();
  };

  // 1) Oblique dense wall at d ~= 5.5 m (cos_inc ~= 0.45, radius = 3.2 mm < 0.5 px footprint).
  const int w = 128, h = 128;
  Camera cam;
  cam.width = w;
  cam.height = h;
  cam.params = {380.0, 380.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<Vec3f> host_rays(size_t(w * h));
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const Eigen::Vector3d ray = cam.Ray(Eigen::Vector2d(double(x) + 0.5, double(y) + 0.5));
      host_rays[size_t(y * w + x)] = Vec3f{float(ray.x()), float(ray.y()), float(ray.z())};
    }

  const float tilt_rad = 63.0f * float(Pi) / 180.0f;
  const Eigen::Vector3f n_wall(std::sin(tilt_rad), 0.f, -std::cos(tilt_rad));
  const unsigned code_wall = encode_oct(n_wall);
  const float plane_d = n_wall.z() * 5.5f;  // plane passes through (0, 0, 5.5)

  std::vector<Surfel> surfels;
  // Dense 4 mm grid in (u, v) on the oblique wall -> ~29 sub-pixel surfels per pixel.
  const Eigen::Vector3f t_u(std::cos(tilt_rad), 0.f, std::sin(tilt_rad));
  const Eigen::Vector3f t_v(0.f, 1.f, 0.f);
  for (int iv = -45; iv <= 45; ++iv) {
    for (int iu = -90; iu <= 90; ++iu) {
      const Eigen::Vector3f pt =
          Eigen::Vector3f(0.f, 0.f, 5.5f) + (0.004f * float(iu)) * t_u + (0.004f * float(iv)) * t_v;
      surfels.push_back(Surfel{Vec3i{int32_t(std::llround(pt.x() * 10000.0)),
                                     int32_t(std::llround(pt.y() * 10000.0)),
                                     int32_t(std::llround(pt.z() * 10000.0))},
                               code_wall, 0.0032f});
    }
  }

  // Dedicated isolated test pixels outside the wall patch (wall covers roughly x in [50..78], y in [51..77]):
  // (a) Sparse planar surfel (normal != 0, radius == 0) at pixel (20, 20) with oblique normal:
  //     tangent intersection lies ~= 8 mm from q (<= NormalRadius) with |t - d| ~= 6.4 mm >> 1 mm,
  //     strictly verifying radius == 0 preserves raw d AND non-grazing normal.
  const Eigen::Vector3d ray_sparse = cam.Ray(Eigen::Vector2d(20.1, 20.5));
  const Eigen::Vector3d p_sparse = 4.0 * ray_sparse;
  surfels.push_back(Surfel{Vec3i{int32_t(std::llround(p_sparse.x() * 10000.0)),
                                 int32_t(std::llround(p_sparse.y() * 10000.0)),
                                 int32_t(std::llround(p_sparse.z() * 10000.0))},
                           code_wall, 0.0f});

  // (b) Grazing planar surfel (den ~= -0.08 > -0.15) at pixel (100, 20), d = 1.5 m, 0.35 px y-offset:
  //     tangent intersection lies ~= 17 mm from q (radius < 17 mm <= NormalRadius) with |t - d| ~= 17 mm >> 1 mm,
  //     strictly verifying den <= -0.15 gates BOTH normal == 0 AND raw depth fallback.
  const Eigen::Vector3d ray_graze = cam.Ray(Eigen::Vector2d(100.5, 20.15));
  const Eigen::Vector3d p_graze = 1.5 * ray_graze;
  const Eigen::Vector3d r_g = ray_graze.normalized();
  const Eigen::Vector3d perp_g = Eigen::Vector3d(0.0, 1.0, 0.0) - r_g.y() * r_g;
  const Eigen::Vector3f n_graze =
      (-0.08 * r_g + std::sqrt(1.0 - 0.08 * 0.08) * perp_g.normalized()).cast<float>().normalized();
  surfels.push_back(Surfel{Vec3i{int32_t(std::llround(p_graze.x() * 10000.0)),
                                 int32_t(std::llround(p_graze.y() * 10000.0)),
                                 int32_t(std::llround(p_graze.z() * 10000.0))},
                           encode_oct(n_graze), 0.0032f});

  // (c) Non-planar foreground point (normal == 0, radius == 0) in front of the wall at pixel (64, 64):
  //     must win atomicMin with depth 2.0 m and normal == 0 (never bleed background wall normal).
  const Eigen::Vector3d ray_fg = cam.Ray(Eigen::Vector2d(64.5, 64.5));
  const Eigen::Vector3d p_fg = 2.0 * ray_fg;
  surfels.push_back(Surfel{Vec3i{int32_t(std::llround(p_fg.x() * 10000.0)),
                                 int32_t(std::llround(p_fg.y() * 10000.0)),
                                 int32_t(std::llround(p_fg.z() * 10000.0))},
                           0u, 0.0f});

  // (d) Far oblique surfel whose pixel-centre plane intersection lies > NormalRadius (3 cm) away:
  //     at pixel (20, 100), d = 25.0 m, off-center by 0.45 px -> tangent offset ~= 6.5 cm > 3 cm.
  //     Must still preserve normal while keeping raw point depth d (no extrapolation outside NormalRadius).
  const Eigen::Vector3d ray_far = cam.Ray(Eigen::Vector2d(20.05, 100.05));
  const Eigen::Vector3d p_far = 25.0 * ray_far;
  surfels.push_back(Surfel{Vec3i{int32_t(std::llround(p_far.x() * 10000.0)),
                                 int32_t(std::llround(p_far.y() * 10000.0)),
                                 int32_t(std::llround(p_far.z() * 10000.0))},
                           code_wall, 0.0032f});

  // (e) Zero-ray out-of-fisheye pixel (100, 100): must not divide by zero, keep raw d, and emit normal == 0.
  host_rays[size_t(100 * w + 100)] = Vec3f{0.f, 0.f, 0.f};
  const Eigen::Vector3d ray_zero = cam.Ray(Eigen::Vector2d(100.1, 100.1));
  const Eigen::Vector3d p_zero = 4.0 * ray_zero;
  surfels.push_back(Surfel{Vec3i{int32_t(std::llround(p_zero.x() * 10000.0)),
                                 int32_t(std::llround(p_zero.y() * 10000.0)),
                                 int32_t(std::llround(p_zero.z() * 10000.0))},
                           code_wall, 0.0032f});

  Projection proj{};
  proj.rotation[0] = 1.f;
  proj.rotation[4] = 1.f;
  proj.rotation[8] = 1.f;
  for (int k = 0; k < 8; ++k)
    proj.params[k] = float(cam.params[k]);
  proj.scales[0] = proj.scales[1] = proj.scales[2] = 0.0001f;
  proj.max_q2 = float(MaxDepth * MaxDepth);

  DeviceBuffer d_pts(surfels.size() * sizeof(Surfel));
  DeviceBuffer d_cam(sizeof(Projection));
  DeviceBuffer d_rays(host_rays.size() * sizeof(Vec3f));
  DeviceBuffer d_nearest(size_t(w * h) * sizeof(float));
  DeviceBuffer d_packed(size_t(w * h) * sizeof(uint64_t));
  std::vector<float> init_nearest(size_t(w * h), std::numeric_limits<float>::infinity());
  std::vector<uint64_t> init_packed(size_t(w * h), ~0ull);
  CopyH2DAsync(d_pts.data, surfels.data(), d_pts.bytes, stream.Handle());
  CopyH2DAsync(d_cam.data, &proj, d_cam.bytes, stream.Handle());
  CopyH2DAsync(d_rays.data, host_rays.data(), d_rays.bytes, stream.Handle());
  CopyH2DAsync(d_nearest.data, init_nearest.data(), d_nearest.bytes, stream.Handle());
  CopyH2DAsync(d_packed.data, init_packed.data(), d_packed.bytes, stream.Handle());

  ProjectNearest(static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
                 static_cast<const Projection*>(d_cam.data),
                 static_cast<const Vec3f*>(d_rays.data), static_cast<float*>(d_nearest.data), w, h,
                 stream.Handle());
  ProjectNearestWithNormals(static_cast<const Surfel*>(d_pts.data), surfels.size(), 1,
                            static_cast<const Projection*>(d_cam.data),
                            static_cast<const Vec3f*>(d_rays.data),
                            static_cast<uint64_t*>(d_packed.data), w, h, stream.Handle());
  stream.Synchronize();

  std::vector<float> out_d(size_t(w * h));
  std::vector<uint64_t> out_p(size_t(w * h));
  CopyD2HAsync(out_d.data(), d_nearest.data, d_nearest.bytes, stream.Handle());
  CopyD2HAsync(out_p.data(), d_packed.data, d_packed.bytes, stream.Handle());
  stream.Synchronize();

  auto unpack_d = [&](int x, int y) -> float {
    const uint64_t pk = out_p[size_t(y * w + x)];
    if (pk == ~0ull)
      return 0.f;
    const uint32_t bits = static_cast<uint32_t>(pk >> 32);
    float d = 0.f;
    std::memcpy(&d, &bits, sizeof(float));
    return d;
  };
  auto unpack_n = [&](int x, int y) -> uint32_t {
    const uint64_t pk = out_p[size_t(y * w + x)];
    return pk == ~0ull ? 0u : static_cast<uint32_t>(pk & 0xffffffffull);
  };

  // Check interior oblique wall patch (excluding foreground pixel (64, 64)).
  int wall_pixels = 0, wall_with_normal = 0;
  std::vector<double> depth_errs;
  for (int y = 58; y <= 70; ++y) {
    for (int x = 58; x <= 70; ++x) {
      if (x == 64 && y == 64)
        continue;
      ++wall_pixels;
      const float d_pk = unpack_d(x, y);
      const float d_nr = out_d[size_t(y * w + x)];
      Require(d_pk > 4.f && d_pk < 7.f, "Interior oblique wall pixel must have valid depth");
      Require(d_pk == d_nr,
              "ProjectNearest and ProjectNearestWithNormals must match depth bit-for-bit on sub-pixel wall");
      const uint32_t nc = unpack_n(x, y);
      if (nc != 0u) {
        ++wall_with_normal;
        const Eigen::Vector3f n_dec = decode_oct(nc);
        const float dot = std::clamp(n_dec.dot(n_wall), -1.f, 1.f);
        const float ang_deg = std::acos(dot) * 180.f / float(Pi);
        Require(ang_deg < 0.5f,
                "Sub-pixel oblique wall normal must match true wall normal, got err=" +
                    std::to_string(ang_deg));
      }
      const Vec3f rv = host_rays[size_t(y * w + x)];
      const float den = n_wall.x() * rv.x + n_wall.y() * rv.y + n_wall.z() * rv.z;
      const double true_d = double(plane_d / den);
      depth_errs.push_back(double(d_pk) - true_d);
    }
  }
  Require(wall_with_normal == wall_pixels,
          "100% of interior sub-pixel oblique wall pixels must preserve valid normals, got " +
              std::to_string(wall_with_normal) + "/" + std::to_string(wall_pixels));
  std::sort(depth_errs.begin(), depth_errs.end());
  const double med_err = depth_errs[depth_errs.size() / 2];
  Require(std::abs(med_err) < 0.0015,
          "Sub-pixel oblique wall must have unbiased pixel-centre plane depth (< 1.5 mm), got " +
              std::to_string(med_err * 1000.0) + " mm");

  // (a) Sparse planar surfel (radius == 0) at (20, 20): raw depth 4.0 m, valid oblique normal, & bit-parity.
  RequireNearScalar(double(unpack_d(20, 20)), 4.0, 1e-3,
                    "Sparse planar surfel (radius==0) must preserve raw depth");
  Require(unpack_d(20, 20) == out_d[size_t(20 * w + 20)],
          "ProjectNearest<false>/<true> depth bit-parity mismatch on sparse planar surfel");
  Require(unpack_n(20, 20) != 0u && decode_oct(unpack_n(20, 20)).dot(n_wall) > 0.999f,
          "Sparse planar surfel (radius==0) must preserve non-grazing oblique normal");

  // (b) Grazing surfel at (100, 20): raw depth 1.5 m, normal == 0, & bit-parity.
  RequireNearScalar(double(unpack_d(100, 20)), 1.5, 1e-3,
                    "Grazing planar surfel must keep raw depth (no plane intersection when den > -0.15)");
  Require(unpack_d(100, 20) == out_d[size_t(20 * w + 100)],
          "ProjectNearest<false>/<true> depth bit-parity mismatch on grazing surfel");
  Require(unpack_n(100, 20) == 0u,
          "Grazing planar surfel (den > -0.15) must emit normal == 0");

  // (c) Non-planar foreground point at (64, 64): depth 2.0 m, normal == 0, & bit-parity.
  RequireNearScalar(double(unpack_d(64, 64)), 2.0, 1e-3,
                    "Non-planar foreground point must win atomicMin depth");
  Require(unpack_d(64, 64) == out_d[size_t(64 * w + 64)],
          "ProjectNearest<false>/<true> depth bit-parity mismatch on non-planar foreground point");
  Require(unpack_n(64, 64) == 0u,
          "Non-planar foreground point must emit normal == 0 without bleeding wall normal");

  // (d) Far oblique surfel beyond NormalRadius at (20, 100): raw depth 25.0 m, valid wall normal, & bit-parity.
  RequireNearScalar(double(unpack_d(20, 100)), 25.0, 2e-3,
                    "Far oblique surfel (> NormalRadius from pixel centre) must keep raw depth");
  Require(unpack_d(20, 100) == out_d[size_t(100 * w + 20)],
          "ProjectNearest<false>/<true> depth bit-parity mismatch on far oblique surfel");
  Require(unpack_n(20, 100) != 0u && decode_oct(unpack_n(20, 100)).dot(n_wall) > 0.999f,
          "Far oblique surfel must still preserve non-grazing normal");

  // (e) Zero-ray pixel at (100, 100): raw depth 4.0 m, normal == 0, & bit-parity.
  RequireNearScalar(double(unpack_d(100, 100)), 4.0, 1e-3,
                    "Zero-ray out-of-fisheye pixel must safely keep raw depth");
  Require(unpack_d(100, 100) == out_d[size_t(100 * w + 100)],
          "ProjectNearest<false>/<true> depth bit-parity mismatch on zero-ray pixel");
  Require(unpack_n(100, 100) == 0u,
          "Zero-ray out-of-fisheye pixel must emit normal == 0");

  // (f) Rolling-shutter sub-pixel planar surfel (!centre): verifies readout-rotated normal and
  //     pixel-centre plane intersection match Rodrigues(s * omega) and ProjectNearest<false> bit-for-bit.
  {
    const Eigen::Vector3d omega_rs(0.02, -0.20, 0.05);
    const double s_rs = (100.5 - 0.5 * double(h)) / double(h);
    const Eigen::Vector3d p_readout = 5.5 * cam.Ray(Eigen::Vector2d(30.15, 100.5));
    const Eigen::Matrix3d r_inv = RodriguesMatrix(-s_rs * omega_rs);
    const Eigen::Vector3d p_world = r_inv * p_readout;
    const Eigen::Vector3f n_world = (r_inv * n_wall.cast<double>()).cast<float>().normalized();
    const std::vector<Surfel> rs_surfels{
        Surfel{Vec3i{int32_t(std::llround(p_world.x() * 10000.0)),
                     int32_t(std::llround(p_world.y() * 10000.0)),
                     int32_t(std::llround(p_world.z() * 10000.0))},
               encode_oct(n_world), 0.0032f}};

    Projection proj_rs = proj;
    proj_rs.rolling = 1;
    proj_rs.axis = 1;
    proj_rs.motion[0] = float(omega_rs.x());
    proj_rs.motion[1] = float(omega_rs.y());
    proj_rs.motion[2] = float(omega_rs.z());

    DeviceBuffer d_rs_pts(rs_surfels.size() * sizeof(Surfel));
    CopyH2DAsync(d_rs_pts.data, rs_surfels.data(), d_rs_pts.bytes, stream.Handle());
    CopyH2DAsync(d_cam.data, &proj_rs, d_cam.bytes, stream.Handle());
    CopyH2DAsync(d_nearest.data, init_nearest.data(), d_nearest.bytes, stream.Handle());
    CopyH2DAsync(d_packed.data, init_packed.data(), d_packed.bytes, stream.Handle());

    ProjectNearest(static_cast<const Surfel*>(d_rs_pts.data), rs_surfels.size(), 1,
                   static_cast<const Projection*>(d_cam.data),
                   static_cast<const Vec3f*>(d_rays.data), static_cast<float*>(d_nearest.data), w,
                   h, stream.Handle());
    ProjectNearestWithNormals(static_cast<const Surfel*>(d_rs_pts.data), rs_surfels.size(), 1,
                              static_cast<const Projection*>(d_cam.data),
                              static_cast<const Vec3f*>(d_rays.data),
                              static_cast<uint64_t*>(d_packed.data), w, h, stream.Handle());
    CopyD2HAsync(out_d.data(), d_nearest.data, d_nearest.bytes, stream.Handle());
    CopyD2HAsync(out_p.data(), d_packed.data, d_packed.bytes, stream.Handle());
    stream.Synchronize();

    const Vec3f rv_rs = host_rays[size_t(100 * w + 30)];
    const double true_rs_d =
        n_wall.cast<double>().dot(p_readout) /
        (double(n_wall.x()) * rv_rs.x + double(n_wall.y()) * rv_rs.y + double(n_wall.z()) * rv_rs.z);
    Require(std::abs(true_rs_d - 5.5) > 0.005,
            "Rolling-shutter test geometry must separate plane intersection from raw d");
    const float rs_d_pk = unpack_d(30, 100);
    RequireNearScalar(double(rs_d_pk), true_rs_d, 0.0015,
                      "Rolling-shutter sub-pixel surfel must evaluate pixel-centre plane depth");
    Require(rs_d_pk == out_d[size_t(100 * w + 30)],
            "Rolling-shutter ProjectNearest<false>/<true> depth bit-parity mismatch");
    const uint32_t rs_nc = unpack_n(30, 100);
    Require(rs_nc != 0u, "Rolling-shutter sub-pixel surfel must preserve readout-rotated normal");
    const float rs_ang =
        std::acos(std::clamp(decode_oct(rs_nc).dot(n_wall), -1.f, 1.f)) * 180.f / float(Pi);
    Require(rs_ang < 0.5f,
            "Rolling-shutter sub-pixel normal must match Rodrigues(s*omega)*n_world, got err=" +
                std::to_string(rs_ang));
  }
}

void TestExportLasPlyCullsIsolatedStrayPoints() {
  TempDirGuard tmp("las_ply_stray_cull");
  const Eigen::Vector3d origin(10.0, -5.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& world) -> std::array<int32_t, 3> {
    return {static_cast<int32_t>(std::llround((world.x() - origin.x()) / scale.x())),
            static_cast<int32_t>(std::llround((world.y() - origin.y()) / scale.y())),
            static_cast<int32_t>(std::llround((world.z() - origin.z()) / scale.z()))};
  };

  std::vector<LasPoint> records;
  // Dense wall at z = 5.0 m: 12x12 points spaced 8 cm apart.
  for (int iy = 0; iy < 12; ++iy) {
    for (int ix = 0; ix < 12; ++ix) {
      LasPoint p{};
      p.raw = to_raw({-0.44 + 0.08 * ix, -0.44 + 0.08 * iy, 5.0});
      p.classification = 2;
      p.rgb = {20000, 30000, 40000};
      records.push_back(p);
    }
  }
  // 1 isolated floating stray point at z = 2.0 m.
  {
    LasPoint p{};
    p.raw = to_raw({0.0, 0.0, 2.0});
    p.classification = 2;
    p.rgb = {60000, 1000, 1000};
    records.push_back(p);
  }
  // 2 floating dust points 2 cm apart at z = 2.5 m.
  for (double dx : {0.0, 0.02}) {
    LasPoint p{};
    p.raw = to_raw({0.5 + dx, 0.5, 2.5});
    p.classification = 2;
    p.rgb = {1000, 60000, 1000};
    records.push_back(p);
  }

  const fs::path las_path = tmp.path / "scene.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(2);
  for (uint32_t i = 0; i < 2; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(),
                             Eigen::Vector3d(i == 0 ? -0.1 : 0.1, 0.0, 0.0));
  }

  std::vector<uint8_t> mem_buf;
  const fs::path ply_mem = tmp.path / "mem.ply";
  const Json rep_mem =
      ExportLasPly(las_path, header, ply_mem, 0.25, &model, {}, {}, nullptr, 2, &mem_buf);
  Require(rep_mem.contains("stray_points_culled"),
          "ExportLasPly report must include stray_points_culled");
  const uint64_t culled = rep_mem.at("stray_points_culled").get<uint64_t>();
  Require(culled >= 2, "Expected at least 2 culled stray vertices, got " + std::to_string(culled));
  const uint64_t n_pts = rep_mem.at("points").get<uint64_t>();
  Require(n_pts >= 60 && mem_buf.size() == size_t(n_pts) * 27u,
          "Wall vertices must be preserved after stray culling, got " + std::to_string(n_pts));
  for (uint64_t k = 0; k < n_pts; ++k) {
    float xyz[3];
    std::memcpy(xyz, mem_buf.data() + size_t(k) * 27u, sizeof(xyz));
    Require(xyz[2] > 4.5f,
            "All stray floating points (z=2.0/2.5) must be culled, found z=" +
                std::to_string(xyz[2]));
  }
  Require(rep_mem.at("bounds_min").at(2).get<double>() > 4.9,
          "bounds_min must be recomputed after stray culling");

  const fs::path ply_disk = tmp.path / "disk.ply";
  const Json rep_disk =
      ExportLasPly(las_path, header, ply_disk, 0.25, &model, {}, {}, nullptr, 2, nullptr);
  Require(rep_disk.at("points") == rep_mem.at("points") &&
              rep_disk.at("stray_points_culled") == rep_mem.at("stray_points_culled"),
          "Disk ExportLasPly must match in-memory stray culling results");
  VerifyInitializationPly(ply_disk, rep_disk.at("points").get<uint64_t>());
}

void TestOptimizationPlaneGatePullsDriftedWallAndBoundsOutlier() {
  const Camera cam = MakeFisheyeCamera(0);
  Reconstruction model;
  model.cameras = {cam, cam};
  const uint32_t n_images = 6;
  model.images.resize(n_images);
  std::vector<Eigen::Vector3d> nav(n_images);
  for (uint32_t i = 0; i < n_images; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    const Eigen::Vector3d c_true(double(i) * 0.8 - 2.0, 0.15 * double(i % 2), 0.0);
    nav[i] = c_true;
    // Start 4 cm drifted in +Z (typical thin-wall/corridor SfM drift).
    const Eigen::Vector3d c_init = c_true + Eigen::Vector3d(0.0, 0.0, 0.04);
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c_init);
  }
  // 36 points on a wall shifted +0.04 m from the true LAS plane z = 4.0 m, plus two outliers:
  // id=0 (+1.5 m gross clutter) and id=1 (+0.15 m locally bent LAS).
  for (int ix = -3; ix <= 2; ++ix) {
    for (int iy = -2; iy <= 3; ++iy) {
      ModelPoint pt;
      pt.xyz = {double(ix) * 0.7, double(iy) * 0.5, 4.04};
      for (uint32_t i = 0; i < n_images; ++i) {
        const Eigen::Vector3d v = model.images[i].pose.Apply(pt.xyz);
        const uint32_t f = uint32_t(model.images[i].pixels.size());
        model.images[i].pixels.push_back(cam.Project(v));
        model.images[i].points.push_back(NoPoint);
        pt.track.push_back({i, f});
      }
      model.points.push_back(std::move(pt));
    }
  }
  model.RebuildReferences();
  std::vector<PlaneConstraint> planes;
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    const double target_z = (id == 0) ? 5.50 : ((id == 1) ? 4.15 : 4.00);
    planes.push_back({id, Eigen::Vector3d(0.0, 0.0, target_z), Eigen::Vector3d::UnitZ(),
                      PlaneBaseSigma});
  }
  const std::array<Camera, 2> initial = model.cameras;
  OptimizationOptions ba_opt;
  ba_opt.workers = 2;
  ba_opt.iterations = 50;
  ba_opt.planes = planes;
  ba_opt.navigation = nav;
  const Json rep = Optimize(model, initial, "fixed", ba_opt);
  Require(rep.at("observations").get<size_t>() > 0, "PlaneGate BA should have observations");
  double max_inlier_err = 0.0;
  for (uint64_t id = 2; id < model.points.size(); ++id)
    max_inlier_err = std::max(max_inlier_err, std::abs(model.points[id].xyz.z() - 4.0));
  Require(max_inlier_err < 0.005,
          "PlaneGate BA must pull 4 cm drifted wall onto z=4.0 m, max err=" +
              std::to_string(max_inlier_err));
  for (uint32_t i = 0; i < n_images; ++i)
    Require(std::abs(model.images[i].pose.Center().z()) < 0.005,
            "PlaneGate BA must pull cameras to z=0.0 m with the wall");
  Require(std::abs(model.points[0].xyz.z() - 4.0) < 0.02,
          "Cauchy PlaneGate must bound +1.5 m outlier plane without dragging point off wall, z=" +
              std::to_string(model.points[0].xyz.z()));
  Require(std::abs(model.points[1].xyz.z() - 4.0) < 0.03,
          "Cauchy PlaneGate must redescend on +15 cm bent-LAS outlier without ripping rays, z=" +
              std::to_string(model.points[1].xyz.z()));
  for (uint64_t id = 2; id < model.points.size(); ++id)
    Require(model.PointError(model.points[id]) < 0.5,
            "Visual reprojection on wall inliers must stay tight after PlaneGate pull");
}

void TestAlignmentThinWallPlanesAndClutterRejection() {
  TempDirGuard tmp("thin_wall_planes");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& p) {
    return std::array<int32_t, 3>{int32_t(std::llround(p.x() / scale.x())),
                                  int32_t(std::llround(p.y() / scale.y())),
                                  int32_t(std::llround(p.z() / scale.z()))};
  };
  std::vector<LasPoint> records;
  // Thin 11 cm two-sided wall: dense face at y = 0.0 (2.5 cm grid), sparser face at y = -0.11
  // (5 cm grid) matching a thin indoor partition where naive k=20 PCA bleeds across both faces.
  for (int ix = -60; ix <= 60; ++ix) {
    for (int iz = 0; iz <= 96; ++iz) {
      LasPoint p{};
      p.raw = to_raw({0.025 * ix, 0.0, 0.025 * iz});
      p.classification = 2;
      records.push_back(p);
    }
  }
  for (int ix = -30; ix <= 30; ++ix) {
    for (int iz = 0; iz <= 48; ++iz) {
      LasPoint p{};
      p.raw = to_raw({0.05 * ix, -0.11, 0.05 * iz});
      p.classification = 2;
      records.push_back(p);
    }
  }
  // 3D volumetric clutter / foliage cube at x in [4.0, 5.5], y in [-0.75, 0.75], z in [0.2, 1.7].
  uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
  auto next_u = [&]() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return double((rng_state * 0x2545f4914f6cdd1dULL) >> 11) * (1.0 / double(1ULL << 53));
  };
  for (int i = 0; i < 4500; ++i) {
    LasPoint p{};
    p.raw = to_raw({4.0 + 1.5 * next_u(), -0.75 + 1.5 * next_u(), 0.2 + 1.5 * next_u()});
    p.classification = 2;
    records.push_back(p);
  }
  const fs::path las_path = tmp.path / "thin_wall.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const fs::path nav_path = tmp.path / "pos.txt";
  const fs::path enh_path = tmp.path / "enh.txt";
  {
    std::ofstream fn(nav_path), fe(enh_path);
    fn << std::fixed << std::setprecision(6);
    fe << std::fixed << std::setprecision(6);
    const std::array<Eigen::Vector3d, 4> pts{{Eigen::Vector3d(0.0, 0.0, 0.0),
                                              Eigen::Vector3d(10.0, 0.0, 0.0),
                                              Eigen::Vector3d(10.0, 10.0, 0.0),
                                              Eigen::Vector3d(0.0, 10.0, 5.0)}};
    for (size_t i = 0; i < pts.size(); ++i) {
      fn << "2400 " << (100.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' ' << (pts[i].y() + 1e3)
         << ' ' << (pts[i].z() + 1e3) << '\n';
      fe << "2400 " << (100.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
         << pts[i].z() << '\n';
    }
  }

  Scene scene;
  scene.las = las_path;
  scene.navigation = nav_path;
  scene.enh = enh_path;
  scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  Reconstruction model;
  model.cameras = scene.cameras;
  model.images.resize(4);
  for (uint32_t i = 0; i < 4; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    // Place cameras looking along +Y (south side) or -Y (north side) so depths stay positive.
    const double cy = (i < 2) ? -2.0 : 2.0;
    const double cx = (i % 2 == 0) ? -0.5 : 0.5;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-cx, -cy, -1.2));
  }
  auto add_pt = [&](const Eigen::Vector3d& xyz) {
    ModelPoint pt;
    pt.xyz = xyz;
    pt.error = 0.5;
    pt.track = {{0, 0}, {1, 0}, {2, 0}};
    model.points.push_back(std::move(pt));
  };
  // 25 query points near South face (y = -0.145, 3.5 cm off the -0.11 face),
  // 25 query points near North face (y = +0.02, 2 cm off the 0.0 face),
  // 25 query points inside the 3D clutter cube.
  const size_t n_south = 25, n_north = 25, n_clutter = 25;
  for (size_t k = 0; k < n_south; ++k)
    add_pt({-0.8 + 0.4 * double(k % 5), -0.145, 0.5 + 0.35 * double(k / 5)});
  for (size_t k = 0; k < n_north; ++k)
    add_pt({-0.8 + 0.4 * double(k % 5), 0.02, 0.5 + 0.35 * double(k / 5)});
  for (size_t k = 0; k < n_clutter; ++k)
    add_pt({4.25 + 0.25 * double(k % 5), -0.4 + 0.2 * double(k / 5), 0.5 + 0.2 * double(k / 5)});

  const auto constraints = LasPlaneConstraints(scene, model, 2, {}, 0.3);
  size_t south_ok = 0, north_ok = 0, clutter_hits = 0;
  for (const auto& c : constraints) {
    if (c.point < n_south) {
      Require(std::abs(c.normal.y()) > 0.98,
              "Thin-wall south face plane normal must align with Y, got " +
                  std::to_string(c.normal.y()));
      Require(std::abs(c.center.y() - (-0.11)) < 0.015,
              "Thin-wall south face plane must snap to y=-0.11 (not bleed to y=0), got " +
                  std::to_string(c.center.y()));
      ++south_ok;
    } else if (c.point < n_south + n_north) {
      Require(std::abs(c.normal.y()) > 0.98 && std::abs(c.center.y()) < 0.015,
              "Thin-wall north face plane must snap to y=0.0");
      ++north_ok;
    } else {
      ++clutter_hits;
    }
  }
  Require(south_ok >= 20, "Thin-wall south face must recover >= 20/25 coherent planes, got " +
                              std::to_string(south_ok));
  Require(north_ok >= 20, "Thin-wall north face must recover >= 20/25 coherent planes, got " +
                              std::to_string(north_ok));
  Require(clutter_hits <= 1, "3D volumetric clutter must not fabricate thin-sheet planes, got " +
                                 std::to_string(clutter_hits));
}

void TestLasDriftWarpHalfSpaceSeparationAndGates() {
  using Anchor = LasDriftWarp::FrameAnchor;

  // 1. Clean scene with <= 12 mm smooth drift must not trigger.
  {
    std::vector<Anchor> clean_frames;
    for (int i = 0; i < 24; ++i) {
      Anchor a;
      a.week_sec = a.full_gps = a.sort_time = double(i);
      a.nav_center = Eigen::Vector3d(double(i) * 0.5, 2.0, 1.5);
      a.drift = Eigen::Vector3d(0.005, 0.010, 0.002);
      clean_frames.push_back(a);
    }
    const auto warp = LasDriftWarp::BuildFromAnchors(clean_frames, nullptr, nullptr, nullptr);
    Require(!warp.Active() && warp.Stats().reason == "below_drift_threshold",
            "Clean scene drift < 35 mm must remain inactive, got " + warp.Stats().reason);
  }

  // 2. Two rooms separated by a 20 cm opaque partition wall (y = +0.10 vs y = -0.10):
  // Room A (y > 0) LAS bent by -0.12 m in Y (so drift = +0.12 m to reach true SfM);
  // Room B (y < 0) LAS bent by +0.02 m in Y (so drift = -0.02 m to reach true SfM).
  std::vector<Anchor> frames;
  for (int i = 0; i < 15; ++i) {
    Anchor a;
    a.week_sec = a.full_gps = a.sort_time = 100.0 + double(i);
    a.nav_center = Eigen::Vector3d(-4.0 + 0.6 * double(i), 2.0, 1.5);
    a.drift = Eigen::Vector3d(0.0, 0.12, 0.0);
    frames.push_back(a);
  }
  for (int i = 0; i < 15; ++i) {
    Anchor a;
    a.week_sec = a.full_gps = a.sort_time = 200.0 + double(i);
    a.nav_center = Eigen::Vector3d(-4.0 + 0.6 * double(i), -2.0, 1.5);
    a.drift = Eigen::Vector3d(0.0, -0.02, 0.0);
    frames.push_back(a);
  }

  std::vector<Eigen::Vector3d> las_bent, las_already_aligned, sfm_pts;
  std::vector<double> las_times;
  // Dense 4 cm wall grids on both faces of the 20 cm partition (x in [-3, 3], z in [0.5, 2.5]),
  // each point stamped at the time the scanner passed in front of that x position.
  for (int ix = -75; ix <= 75; ++ix) {
    const double x = double(ix) * 0.04;
    const double local_dt = std::clamp((x + 4.0) / 0.6, 0.0, 14.0);
    for (int iz = 12; iz <= 62; ++iz) {
      const double z = double(iz) * 0.04;
      // Room A face (scanned as robot walks past y = +2.0)
      las_bent.emplace_back(x, 0.10, z);
      las_already_aligned.emplace_back(x, 0.22, z);
      las_times.push_back(100.0 + local_dt);
      // Room B face (scanned as robot walks past y = -2.0)
      las_bent.emplace_back(x, -0.10, z);
      las_already_aligned.emplace_back(x, -0.12, z);
      las_times.push_back(200.0 + local_dt);
    }
  }
  // True SfM sparse points on both unbent faces.
  for (int ix = -15; ix <= 15; ++ix) {
    for (int iz = 2; iz <= 5; ++iz) {
      const double x = double(ix) * 0.15;
      const double z = 0.6 + double(iz) * 0.35;
      sfm_pts.emplace_back(x, 0.22, z);
      sfm_pts.emplace_back(x, -0.12, z);
    }
  }

  const auto warp = LasDriftWarp::BuildFromAnchors(frames, &las_bent, &las_times, &sfm_pts);
  Require(warp.Active() && warp.Stats().reason == "active",
          "Bent two-room LAS must activate LasDriftWarp, got reason=" + warp.Stats().reason);
  Require(warp.Stats().p2p_p90_before_m > 0.10 && warp.Stats().p2p_p90_after_m < 0.01,
          "Warp must collapse p2p P90 from >100 mm to <10 mm, got " +
              std::to_string(warp.Stats().p2p_p90_before_m * 1e3) + " -> " +
              std::to_string(warp.Stats().p2p_p90_after_m * 1e3) + " mm");
  Require(warp.Stats().planar_valid_after * 10 >= warp.Stats().planar_valid_before * 9,
          "Half-space warp must preserve >= 90% planar validity");

  // Opposite faces of the 20 cm wall must receive completely independent room shifts (no bleed).
  const Eigen::Vector3d d_room_a = warp.Displacement(Eigen::Vector3d(0.0, 0.10, 1.5), 107.0);
  const Eigen::Vector3d d_room_b = warp.Displacement(Eigen::Vector3d(0.0, -0.10, 1.5), 207.0);
  Require(std::abs(d_room_a.y() - 0.12) < 0.005,
          "Room A face must shift +120 mm without Room B bleed, got " +
              std::to_string(d_room_a.y() * 1e3) + " mm");
  Require(std::abs(d_room_b.y() - (-0.02)) < 0.005,
          "Room B face must shift -20 mm without Room A bleed, got " +
              std::to_string(d_room_b.y() * 1e3) + " mm");

  // Verify WarpChunkToRaw round-trip precision on a converted (rotated + translated) LAS header.
  LasHeader hdr;
  hdr.format = 3;
  hdr.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
  hdr.origin = Eigen::Vector3d(100.0, -50.0, 10.0);
  hdr.converted = true;
  hdr.frame.scale = 1.0;
  hdr.frame.rotation = Eigen::Quaterniond(Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()));
  hdr.frame.translation = Eigen::Vector3d(-12.5, 4.2, -1.8);
  std::vector<LasPoint> chunk(2);
  const std::array<Eigen::Vector3d, 2> test_world = {Eigen::Vector3d(0.0, 0.10, 1.5),
                                                     Eigen::Vector3d(0.0, -0.10, 1.5)};
  const std::array<double, 2> test_t = {107.0, 207.0};
  for (size_t i = 0; i < 2; ++i) {
    const Eigen::Vector3d file_p =
        hdr.frame.rotation.conjugate() * (test_world[i] - hdr.frame.translation);
    for (int k = 0; k < 3; ++k)
      chunk[i].raw[k] = int32_t(std::llround((file_p[k] - hdr.origin[k]) / hdr.scale[k]));
    chunk[i].gps_time = test_t[i];
  }
  warp.WarpChunkToRaw(hdr, chunk, 2);
  const Eigen::Vector3d w0 = LasCoordinates(hdr, chunk[0]);
  const Eigen::Vector3d w1 = LasCoordinates(hdr, chunk[1]);
  Require((w0 - Eigen::Vector3d(0.0, 0.22, 1.5)).norm() < 0.005,
          "WarpChunkToRaw converted Room A round-trip error too large");
  Require((w1 - Eigen::Vector3d(0.0, -0.12, 1.5)).norm() < 0.005,
          "WarpChunkToRaw converted Room B round-trip error too large");

  // 3. Bad POS guard: if LAS is already aligned with SfM despite large nav drift, gate must reject.
  const auto rejected =
      LasDriftWarp::BuildFromAnchors(frames, &las_already_aligned, &las_times, &sfm_pts);
  Require(!rejected.Active(),
          "Acceptance gate must reject warp when nav drifted but LAS already matches SfM");
}

void TestExportLasPlyCoverageFirstAndOrientationInvariance() {
  TempDirGuard tmp("las_ply_coverage_first");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& w) -> std::array<int32_t, 3> {
    return {int32_t(std::llround((w.x() - origin.x()) / scale.x())),
            int32_t(std::llround((w.y() - origin.y()) / scale.y())),
            int32_t(std::llround((w.z() - origin.z()) / scale.z()))};
  };

  // Build two disjoint <=5 m corridor slabs of 10x10 parent (0.20 m) voxels = 400 fine (0.10 m)
  // voxels each: a horizontal Z=3.0 m slab (dz_world = 0) and a vertical X=1.6 m slab (dz_world > 0).
  auto build_las = [&](const fs::path& path, bool textured_wall) {
    std::vector<LasPoint> records;
    records.reserve(2400);
    // Horizontal slab: x in [-1.0, 1.0), y in [-1.0, 1.0), z = 3.0 m (10x10 parents, 20x20 fine).
    for (int fy = 0; fy < 20; ++fy) {
      for (int fx = 0; fx < 20; ++fx) {
        const double cx = -1.0 + (fx + 0.5) * 0.10;
        const double cy = -1.0 + (fy + 0.5) * 0.10;
        for (int s = 0; s < 3; ++s) {
          LasPoint p{};
          p.raw = to_raw(Eigen::Vector3d(cx + 0.01 * (s - 1), cy + 0.01 * (s - 1), 3.0));
          p.classification = 2;
          p.rgb = {32000, 32000, 32000};
          records.push_back(p);
        }
      }
    }
    // Vertical slab: x = 1.6 m, y in [-1.0, 1.0), z in [1.6, 3.6) (10x10 parents, 20x20 fine).
    for (int fz = 0; fz < 20; ++fz) {
      for (int fy = 0; fy < 20; ++fy) {
        const double cy = -1.0 + (fy + 0.5) * 0.10;
        const double cz = 1.6 + (fz + 0.5) * 0.10;
        for (int s = 0; s < 3; ++s) {
          LasPoint p{};
          p.raw = to_raw(Eigen::Vector3d(1.6, cy + 0.01 * (s - 1), cz + 0.03 * (s - 1)));
          p.classification = 2;
          if (textured_wall) {
            const uint16_t v = (s == 0) ? 4000 : ((s == 1) ? 32000 : 60000);
            p.rgb = {v, v, v};
          } else {
            p.rgb = {32000, 32000, 32000};
          }
          records.push_back(p);
        }
      }
    }
    WriteSyntheticLas12Format2(path, origin, scale, records);
  };

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(1);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose = Pose{};

  auto count_parent_cells = [](const std::vector<uint8_t>& buf, size_t& horiz_parents,
                               size_t& vert_parents, size_t& horiz_pts, size_t& vert_pts) {
    std::set<std::array<int, 3>> hp, vp;
    horiz_pts = vert_pts = 0;
    const size_t n = buf.size() / 27u;
    for (size_t i = 0; i < n; ++i) {
      float xyz[3];
      std::memcpy(xyz, buf.data() + i * 27u, sizeof(xyz));
      const std::array<int, 3> cell{int(std::floor(xyz[0] / 0.20f)),
                                    int(std::floor(xyz[1] / 0.20f)),
                                    int(std::floor(xyz[2] / 0.20f))};
      if (xyz[0] < 1.2f) {
        hp.insert(cell);
        ++horiz_pts;
      } else {
        vp.insert(cell);
        ++vert_pts;
      }
    }
    horiz_parents = hp.size();
    vert_parents = vp.size();
  };

  // 1. Coverage-first refinement (ref=200 < cap=350 < fine=800) with high-contrast vertical wall
  //    vs flat horizontal floor: every 0.20 m parent on BOTH slabs must be 100% covered.
  const fs::path las_textured = tmp.path / "textured.las";
  build_las(las_textured, true);
  const LasHeader hdr_tex = ReadLasHeader(las_textured);
  std::vector<uint8_t> buf_seq, buf_par;
  const Json rep_cov_seq = ExportLasPly(
      las_textured, hdr_tex, tmp.path / "cov_seq.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 350ULL; }, {}, nullptr, 1, &buf_seq);
  const Json rep_cov_par = ExportLasPly(
      las_textured, hdr_tex, tmp.path / "cov_par.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 350ULL; }, {}, nullptr, 4, &buf_par);
  Require(rep_cov_seq.at("voxel_points_before_cap").get<uint64_t>() == 200ULL &&
              rep_cov_seq.at("fine_voxel_points").get<uint64_t>() == 800ULL,
          "Unexpected base/fine voxel counts in coverage-first fixture");
  Require(rep_cov_seq.at("points").get<uint64_t>() == 350ULL &&
              rep_cov_seq.at("subsampling_mode").get<std::string>() ==
                  "adaptive_near_fine_coverage" &&
              std::abs(rep_cov_seq.at("near_voxel_size_m").get<double>() - 0.10) < 1e-9,
          "Expected adaptive_near_fine_coverage mode at 0.10 m near voxel");
  Require(buf_seq == buf_par, "Coverage-first fine sampling must be bit-identical across workers");
  size_t hp = 0, vp = 0, hpts = 0, vpts = 0;
  count_parent_cells(buf_seq, hp, vp, hpts, vpts);
  Require(hp == 100 && vp == 100,
          "Coverage-first refinement must cover 100% of parent voxels on both floor and wall, got " +
              std::to_string(hp) + "/" + std::to_string(vp));
  Require(hpts > 100 && vpts > hpts,
          "Surplus refinement budget should refine both slabs while favoring textured wall, got " +
              std::to_string(hpts) + " vs " + std::to_string(vpts));

  // 2. Cap equal to base coarse count (cap=200 == ref=200): stays at 0.20 m with 100% coverage.
  std::vector<uint8_t> buf_exact;
  const Json rep_exact = ExportLasPly(
      las_textured, hdr_tex, tmp.path / "exact.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 200ULL; }, {}, nullptr, 2, &buf_exact);
  Require(rep_exact.at("points").get<uint64_t>() == 200ULL &&
              rep_exact.at("subsampling_mode").get<std::string>() == "all" &&
              std::abs(rep_exact.at("near_voxel_size_m").get<double>() - 0.20) < 1e-9,
          "Cap == ref_voxel_vertices must keep base coarse voxel coverage without splitting");
  count_parent_cells(buf_exact, hp, vp, hpts, vpts);
  Require(hp == 100 && vp == 100, "Base coarse mode must preserve 100% of floor and wall parents");

  // 3. Cap below base coarse count (cap=120 < ref=200) on uniform-RGB horizontal vs vertical slabs:
  //    survival must be orientation-invariant (no dz_world bias starving horizontal floors).
  const fs::path las_uniform = tmp.path / "uniform.las";
  build_las(las_uniform, false);
  const LasHeader hdr_uni = ReadLasHeader(las_uniform);
  std::vector<uint8_t> buf_uni_seq, buf_uni_par;
  const Json rep_uni_seq = ExportLasPly(
      las_uniform, hdr_uni, tmp.path / "uni_seq.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 120ULL; }, {}, nullptr, 1, &buf_uni_seq);
  const Json rep_uni_par = ExportLasPly(
      las_uniform, hdr_uni, tmp.path / "uni_par.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 120ULL; }, {}, nullptr, 4, &buf_uni_par);
  Require(rep_uni_seq.at("points").get<uint64_t>() == 120ULL &&
              rep_uni_seq.at("subsampling_mode").get<std::string>() == "importance_tiered" &&
              std::abs(rep_uni_seq.at("near_voxel_size_m").get<double>() - 0.20) < 1e-9,
          "Cap < ref_voxel_vertices must use coarse importance_tiered mode");
  Require(buf_uni_seq == buf_uni_par,
          "Coarse importance_tiered sampling must be bit-identical across workers");
  count_parent_cells(buf_uni_seq, hp, vp, hpts, vpts);
  Require(hpts >= 52 && hpts <= 68 && vpts >= 52 && vpts <= 68,
          "Horizontal floor and vertical wall must survive equally without Z-axis bias, got " +
              std::to_string(hpts) + " vs " + std::to_string(vpts));
}

void TestSolversP3PAndRobustSimilarityEdgeCases() {
  // 1. SolveP3P across wide geometric conditioning (skinny, small-baseline, large-coord, wide-FOV,
  //    and exact A ~ 0 projective-root configurations).
  std::mt19937 rng(20261222u);
  std::uniform_real_distribution<double> u_ang(-1.0, 1.0);
  const std::vector<double> scales = {1e-3, 1.0, 2500.0};
  for (double sc : scales) {
    for (int trial = 0; trial < 40; ++trial) {
      const Eigen::Vector3d axis = Eigen::Vector3d(u_ang(rng), u_ang(rng), u_ang(rng)).normalized();
      const Eigen::Quaterniond q_gt(Eigen::AngleAxisd(0.9 * u_ang(rng), axis));
      const Eigen::Vector3d c_gt(sc * u_ang(rng), sc * u_ang(rng), sc * u_ang(rng));
      const Eigen::Vector3d t_gt = -(q_gt * c_gt);
      std::array<Eigen::Vector3d, 3> world_pts{};
      std::array<Eigen::Vector3d, 3> rays{};
      bool ok_geom = true;
      for (int k = 0; k < 3; ++k) {
        // Include near-90-deg and >90-deg wide fisheye rays as well as asymmetric depths.
        const double depth = sc * (0.4 + (k == 0 ? 0.15 : (k == 1 ? 1.8 : 4.2)) * (0.5 + 0.5 * std::abs(u_ang(rng))));
        const double az = (2.0 * Pi / 3.0) * k + 0.25 * u_ang(rng);
        const double el = (trial % 5 == 0 && k == 2) ? (95.0 * Pi / 180.0) : ((25.0 + 20.0 * k) * Pi / 180.0);
        const Eigen::Vector3d ray(std::sin(el) * std::cos(az), std::sin(el) * std::sin(az), std::cos(el));
        rays[size_t(k)] = ray.normalized();
        world_pts[size_t(k)] = q_gt.conjugate() * (depth * rays[size_t(k)] - t_gt);
      }
      const Eigen::Vector3d ab = world_pts[1] - world_pts[0];
      const Eigen::Vector3d ac = world_pts[2] - world_pts[0];
      if (ab.cross(ac).norm() <= 1e-4 * ab.norm() * ac.norm())
        ok_geom = false;
      if (!ok_geom)
        continue;
      const auto poses = SolveP3P(world_pts, rays);
      bool matched = false;
      for (const auto& p : poses) {
        if (p.Rotation().angularDistance(q_gt) < 1e-5 &&
            (p.Center() - c_gt).norm() < 1e-4 * sc) {
          matched = true;
          break;
        }
      }
      Require(matched, "SolveP3P failed to recover ground-truth pose at scale " + std::to_string(sc) +
                           " trial " + std::to_string(trial));
    }
  }

  // 2. RobustSimilarity must survive collinear/coincident target subsets without throwing.
  const Similarity gt{1.25, Eigen::Quaterniond(Eigen::AngleAxisd(0.4, Eigen::Vector3d(0.3, -0.5, 0.8).normalized())),
                      Eigen::Vector3d(12.0, -7.5, 3.2)};
  std::vector<Eigen::Vector3d> src, dst;
  for (int i = 0; i < 20; ++i) {
    const double ang = 0.31 * i;
    const Eigen::Vector3d p(std::cos(ang) * (2.0 + 0.1 * i), std::sin(ang) * 3.0, 0.2 * (i % 5));
    src.push_back(p);
    // Inject 4 coincident/collinear degenerate target outliers that would crash FitSimilarity if uncaught.
    if (i < 4)
      dst.emplace_back(100.0, 100.0, 100.0);
    else
      dst.push_back(gt.Apply(p));
  }
  const Similarity fit = RobustSimilarity(src, dst, 0.05);
  RequireNearScalar(fit.scale, gt.scale, 1e-6, "RobustSimilarity scale mismatch");
  Require(fit.rotation.angularDistance(gt.rotation) < 1e-6, "RobustSimilarity rotation mismatch");
  RequireNear(fit.translation, gt.translation, 1e-5, "RobustSimilarity translation mismatch");
}

void TestVerifyKnownRotationUsesFreePoseInliers() {
  Scene scene;
  scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  scene.images.resize(2);
  scene.images[0].id = 0;
  scene.images[0].camera = 0;
  scene.images[1].id = 1;
  scene.images[1].camera = 0;

  Reconstruction model;
  model.cameras = scene.cameras;
  model.images.resize(2);
  model.images[0].camera = 0;
  model.images[1].camera = 0;

  // True relative rotation is 4.0 deg off R_prior (enough for R_prior epipolar lines to exceed
  // 30 px on f=1120 so R_prior 2-pt RANSAC finds < 24 loose inliers, while <= 5 deg refinement
  // gate still admits the true rotation when seeded from free_pose with its own inliers).
  const Eigen::Matrix3d R_prior = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d R_true =
      Eigen::AngleAxisd(4.0 * Pi / 180.0, Eigen::Vector3d(0.2, 0.95, 0.24).normalized())
          .toRotationMatrix();
  const Eigen::Vector3d t_true = Eigen::Vector3d(1.0, 0.12, -0.08).normalized();
  Pose pose_a, pose_b;
  pose_b.Set(Eigen::Quaterniond(R_true), t_true);

  MatchSet matches{0, 1, {}};
  std::mt19937 rng(777u);
  std::uniform_real_distribution<double> u_xy(-2.5, 2.5), u_z(2.5, 8.0);
  const auto& cam = model.cameras[0];
  for (int i = 0; i < 80; ++i) {
    const Eigen::Vector3d X(u_xy(rng), u_xy(rng), u_z(rng));
    const Eigen::Vector3d va = pose_a.Apply(X);
    const Eigen::Vector3d vb = pose_b.Apply(X);
    if (va.z() <= 0.5 || vb.z() <= 0.5)
      continue;
    const Eigen::Vector2d pa = cam.Project(va);
    const Eigen::Vector2d pb = cam.Project(vb);
    if (pa.x() < 200 || pa.x() > cam.width - 200 || pa.y() < 200 || pa.y() > cam.height - 200 ||
        pb.x() < 200 || pb.x() > cam.width - 200 || pb.y() < 200 || pb.y() > cam.height - 200)
      continue;
    const uint32_t fa = uint32_t(model.images[0].pixels.size());
    const uint32_t fb = uint32_t(model.images[1].pixels.size());
    model.images[0].pixels.push_back(pa);
    model.images[1].pixels.push_back(pb);
    matches.matches.push_back({fa, fb, 0.95f});
  }
  Require(matches.matches.size() >= 50, "Synthetic two-view fixture needs >= 50 matches");

  // Seed free_pose slightly perturbed from R_true (still within 5 deg of R_prior).
  Pose free_pose;
  free_pose.Set(
      Eigen::Quaterniond(
          Eigen::AngleAxisd(0.4 * Pi / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix() * R_true),
      t_true);
  const Pair verified = VerifyKnownRotation(scene, model, matches, R_prior, &free_pose);
  Require(verified.inliers.size() >= 45,
          "VerifyKnownRotation must recover valid free_pose via its own inliers, got " +
              std::to_string(verified.inliers.size()));
  const double err_deg =
      RotationAngleDeg(verified.relative.Rotation().toRotationMatrix() * R_true.transpose());
  Require(err_deg < 0.8, "Recovered rotation should match ground truth, err_deg=" +
                             std::to_string(err_deg));

  // Verify a bogus free_pose 8 deg away from R_prior (with matching 8 deg geometry) is still rejected.
  const Eigen::Matrix3d R_far =
      Eigen::AngleAxisd(8.0 * Pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
  Pose bogus_pose;
  bogus_pose.Set(Eigen::Quaterniond(R_far), t_true);
  Reconstruction model_far = model;
  model_far.images[0].pixels.clear();
  model_far.images[1].pixels.clear();
  MatchSet matches_far{0, 1, {}};
  for (int i = 0; i < 80; ++i) {
    const Eigen::Vector3d X(u_xy(rng), u_xy(rng), u_z(rng));
    const Eigen::Vector3d vb = bogus_pose.Apply(X);
    if (X.z() <= 0.5 || vb.z() <= 0.5)
      continue;
    const uint32_t fa = uint32_t(model_far.images[0].pixels.size());
    const uint32_t fb = uint32_t(model_far.images[1].pixels.size());
    model_far.images[0].pixels.push_back(cam.Project(X));
    model_far.images[1].pixels.push_back(cam.Project(vb));
    matches_far.matches.push_back({fa, fb, 0.95f});
  }
  const Pair rejected = VerifyKnownRotation(scene, model_far, matches_far, R_prior, &bogus_pose);
  Require(rejected.inliers.empty(),
          "VerifyKnownRotation must still reject >5 deg rotation discrepancy from R_prior");
}

void TestEstimateImuTimeOffsetRecoversLargeOffset() {
  TempDirGuard tmp("imu_time_offset_large");
  const fs::path pos_path = tmp.path / "pos.txt";
  const fs::path enh_path = tmp.path / "pos_enh.txt";

  // 200 Hz synthetic trajectory over [100.0, 108.0] s with sinusoidal yaw (up to 140 deg/s).
  // A 45 ms clock offset causes > 2.5 deg boresight scatter at dt = 0, which previously aborted
  // EstimateImuTimeOffset with "attitude_unverified_at_zero" before searching [-80, +80] ms.
  auto body_rot_at = [](double t) {
    const double u = t - 100.0;
    const double yaw_deg = 70.0 * std::sin(2.0 * u);
    const double pitch_deg = 12.0 * std::cos(1.3 * u);
    const double roll_deg = 8.0 * std::sin(1.7 * u);
    const Eigen::Matrix3d rot =
        (Eigen::AngleAxisd(yaw_deg * Pi / 180.0, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(pitch_deg * Pi / 180.0, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(roll_deg * Pi / 180.0, Eigen::Vector3d::UnitY()))
            .toRotationMatrix();
    return std::tuple<Eigen::Quaterniond, double, double, double>(
        Eigen::Quaterniond(rot).normalized(), pitch_deg, roll_deg, yaw_deg);
  };
  {
    std::ofstream f_pos(pos_path), f_enh(enh_path);
    Require(bool(f_pos) && bool(f_enh), "Failed to open synthetic POS files");
    f_pos.precision(9);
    f_enh.precision(9);
    for (int k = 0; k <= 1600; ++k) {
      const double t = 100.0 + 0.005 * k;
      const double u = t - 100.0;
      const double x = 10.0 * std::cos(0.2 * u);
      const double y = 10.0 * std::sin(0.2 * u);
      const double z = 0.2 * std::sin(u);
      const auto [q, pitch_deg, roll_deg, yaw_deg] = body_rot_at(t);
      (void)q;
      f_pos << "2400 " << std::fixed << t << " " << x << " " << y << " " << z
            << " 0 0 0 " << pitch_deg << " " << roll_deg << " " << yaw_deg << "\n";
      f_enh << "2400 " << std::fixed << t << " " << x << " " << y << " " << z
            << " 0 0 0 " << pitch_deg << " " << roll_deg << " " << yaw_deg << "\n";
    }
  }

  Scene scene;
  scene.navigation = pos_path;
  scene.enh = enh_path;
  scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  Reconstruction model;
  model.cameras = scene.cameras;

  constexpr double kTrueOffsetS = 0.045;
  const std::array<Eigen::Quaterniond, 2> boresights = {
      Eigen::Quaterniond(Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, 0.8, -0.5).normalized())),
      Eigen::Quaterniond(Eigen::AngleAxisd(-1.1, Eigen::Vector3d(-0.6, 0.5, 0.6).normalized()))};
  for (int i = 0; i < 20; ++i) {
    const double t_true = 101.0 + 0.3 * i;
    const auto [q_b2w, p_d, r_d, y_d] = body_rot_at(t_true);
    (void)p_d;
    (void)r_d;
    (void)y_d;
    for (uint32_t cid = 0; cid < 2; ++cid) {
      Exposure exp;
      exp.id = uint32_t(scene.images.size());
      exp.camera = cid;
      exp.frame = i;
      exp.week = 2400;
      exp.seconds = t_true - kTrueOffsetS;
      exp.pose_seconds = t_true - kTrueOffsetS;
      scene.images.push_back(exp);

      ModelImage im;
      im.camera = cid;
      im.registered = true;
      // pose.Rotation() = R_b2c * R_w2b(t_true) so pose.Rotation() * q_b2w(t_pos + dt) == R_b2c at dt = kTrueOffsetS.
      im.pose.Set((boresights[cid] * q_b2w.conjugate()).normalized(), Eigen::Vector3d::Zero());
      model.images.push_back(im);
    }
  }

  Json report;
  const double est_dt = EstimateImuTimeOffset(scene, model, report);
  Require(report.at("used").get<bool>(),
          "EstimateImuTimeOffset must recover large offset even when dt=0 exceeds 2 deg, report=" +
              report.dump());
  Require(report.at("scoring_mode").get<std::string>() == "global",
          "Recoverable offset must lock global scoring mode");
  RequireNearScalar(est_dt, kTrueOffsetS, 0.001, "Estimated IMU time offset mismatch");
  Require(report.at("after_median_deg").get<double>() < 0.2,
          "Post-offset boresight median should drop near zero");

  // Also test the asymmetric case where lens 0 fails quaternion convergence at dt=0 while lens 1
  // happens to have a tiny median (finite base.combined_median, !base.ok): EstimateImuTimeOffset
  // must still adopt kTrueOffsetS once both lenses pass.
  Scene asym_scene;
  asym_scene.navigation = pos_path;
  asym_scene.enh = enh_path;
  asym_scene.cameras = scene.cameras;
  Reconstruction asym_model;
  asym_model.cameras = scene.cameras;
  for (int i = 0; i < 20; ++i) {
    // Lens 0 sampled during fast rotation (large scatter at dt=0 -> !ok); lens 1 sampled near
    // stationary turning points (small scatter at dt=0, finite base.combined_median).
    const double t_fast = 101.0 + 0.3 * i;
    const double t_slow = 100.0 + (Pi / 4.0) + 0.002 * (i - 10);
    for (uint32_t cid = 0; cid < 2; ++cid) {
      const double t_true = (cid == 0) ? t_fast : t_slow;
      const auto [q_b2w, p_d, r_d, y_d] = body_rot_at(t_true);
      (void)p_d;
      (void)r_d;
      (void)y_d;
      Exposure exp;
      exp.id = uint32_t(asym_scene.images.size());
      exp.camera = cid;
      exp.frame = i;
      exp.week = 2400;
      exp.seconds = t_true - kTrueOffsetS;
      exp.pose_seconds = t_true - kTrueOffsetS;
      asym_scene.images.push_back(exp);

      ModelImage im;
      im.camera = cid;
      im.registered = true;
      im.pose.Set((boresights[cid] * q_b2w.conjugate()).normalized(), Eigen::Vector3d::Zero());
      asym_model.images.push_back(im);
    }
  }
  Json asym_report;
  const double asym_dt = EstimateImuTimeOffset(asym_scene, asym_model, asym_report);
  Require(asym_report.at("used").get<bool>(),
          "EstimateImuTimeOffset must accept valid offset when !base.ok even with finite single-lens "
          "base median, report=" +
              asym_report.dump());
  RequireNearScalar(asym_dt, kTrueOffsetS, 0.001, "Asymmetric IMU time offset mismatch");

  // Bent-SLAM relative IMU consistency check: a 6 deg global yaw bend pushes global boresight
  // scatter to ~3 deg (> 2 deg cliff), yet consecutive excited frames remain < 0.3 deg consistent;
  // meanwhile a static-identity or sign-inverted IMU must still be strictly rejected.
  {
    Scene b_scene;
    b_scene.cameras = scene.cameras;
    Reconstruction b_model;
    b_model.cameras = scene.cameras;
    std::vector<Eigen::Quaterniond> body_bent, body_static, body_wrong;
    constexpr int kFrames = 30;
    for (int i = 0; i < kFrames; ++i) {
      const double t = 100.0 + 0.5 * i;
      const double yaw_true = 0.25 * i;
      const double pitch_true = 0.12 * std::sin(0.5 * i);
      const Eigen::Quaterniond q_true(
          Eigen::AngleAxisd(yaw_true, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(pitch_true, Eigen::Vector3d::UnitX()));
      // Smooth world-frame SLAM heading bend spanning [-4.5, +4.5] deg (~2.5 deg median scatter).
      const double bend_rad = (-4.5 + 9.0 * double(i) / double(kFrames - 1)) * Pi / 180.0;
      const Eigen::Quaterniond q_bend(Eigen::AngleAxisd(bend_rad, Eigen::Vector3d::UnitZ()));
      Exposure exp;
      exp.id = uint32_t(i);
      exp.camera = 0;
      exp.frame = i;
      exp.week = 2400;
      exp.seconds = t;
      exp.pose_seconds = t;
      b_scene.images.push_back(exp);
      ModelImage im;
      im.camera = 0;
      im.registered = true;
      im.pose.Set((boresights[0] * q_true.conjugate()).normalized(), Eigen::Vector3d::Zero());
      b_model.images.push_back(im);
      body_bent.push_back((q_bend * q_true).normalized());
      body_static.push_back(Eigen::Quaterniond::Identity());
      body_wrong.push_back(q_true.conjugate().normalized());
    }
    const auto r_bent = EvaluateLensImuConsistency(b_scene, b_model, body_bent, 0);
    Require(r_bent.global_median_deg > 2.0 && r_bent.verified && r_bent.verified_via_relative &&
                r_bent.relative_median_deg < 0.6,
            "Bent-SLAM trajectory must verify via drift-invariant relative consistency");
    const auto r_static = EvaluateLensImuConsistency(b_scene, b_model, body_static, 0);
    Require(!r_static.verified, "Static-identity IMU must be rejected");
    const auto r_wrong = EvaluateLensImuConsistency(b_scene, b_model, body_wrong, 0);
    Require(!r_wrong.verified, "Sign-inverted/wrong-convention IMU must be rejected");

    // Review Important #1: RefreshFromNavigationModel must NOT overwrite a verified drift-free
    // relative hand-eye boresight with a globally bent Markley mean when verified_via_relative.
    ImuPriorContext ctx;
    ctx.available = true;
    ctx.body_rotation = body_bent;
    ctx.boresight[0] = boresights[0].toRotationMatrix();
    ctx.verified[0] = true;
    ctx.boresight_median_deg[0] = 0.2;
    ctx.source[0] = "hand_eye";
    ctx.RefreshFromNavigationModel(b_scene, b_model);
    Require(ctx.source[0] == "hand_eye",
            "Bent SLAM refresh must keep drift-free hand_eye boresight source, got " +
                ctx.source[0]);
    Require((ctx.boresight[0] - boresights[0].toRotationMatrix()).norm() < 1e-12,
            "Bent SLAM refresh must not contaminate exact hand_eye boresight matrix");
  }

  // Review Critical #2: EstimateImuTimeOffset must lock a single scoring mode across all dt
  // candidates so crossing the 2.0 deg global threshold cannot jump to a smaller relative score
  // and adopt a wrong clock offset. Here dt=0 has ~1.80 deg global bend (<= 2.0 deg), while any
  // non-zero dt increases global scatter > 2.0 deg (with small relative delta).
  {
    Scene cliff_scene;
    cliff_scene.navigation = pos_path;
    cliff_scene.enh = enh_path;
    cliff_scene.cameras = scene.cameras;
    Reconstruction cliff_model;
    cliff_model.cameras = scene.cameras;
    constexpr int kN = 24;
    for (int i = 0; i < kN; ++i) {
      // Sample 2 exact periods of yaw(u) = 70*sin(2u) (period = Pi): halves i=0..11 (-1.80 deg)
      // and i=12..23 (+1.80 deg) have identical yaw-rate distributions, so dt = 0 is the exact
      // global minimum (1.80 deg <= 2.0 deg) while any large |dt| crosses the 2.0 deg cliff.
      const double t_true = 100.5 + (Pi / 12.0) * i;
      const auto [q_b2w, p_d, r_d, y_d] = body_rot_at(t_true);
      (void)p_d;
      (void)r_d;
      (void)y_d;
      const double bend_rad = (i < kN / 2 ? -1.80 : 1.80) * Pi / 180.0;
      const Eigen::Quaterniond q_bend(Eigen::AngleAxisd(bend_rad, Eigen::Vector3d::UnitZ()));
      for (uint32_t cid = 0; cid < 2; ++cid) {
        Exposure exp;
        exp.id = uint32_t(cliff_scene.images.size());
        exp.camera = cid;
        exp.frame = i;
        exp.week = 2400;
        exp.seconds = t_true;
        exp.pose_seconds = t_true;
        cliff_scene.images.push_back(exp);
        ModelImage im;
        im.camera = cid;
        im.registered = true;
        im.pose.Set((boresights[cid] * (q_bend * q_b2w).conjugate()).normalized(),
                    Eigen::Vector3d::Zero());
        cliff_model.images.push_back(im);
      }
    }
    Json cliff_report;
    const double cliff_dt = EstimateImuTimeOffset(cliff_scene, cliff_model, cliff_report);
    Require(cliff_report.at("scoring_mode").get<std::string>() == "global",
            "Near-2deg scene must lock global scoring mode, got " + cliff_report.dump());
    Require(std::abs(cliff_dt) < 0.005,
            "Near-2deg scene must NOT jump across 2 deg cliff to bogus offset, got " +
                std::to_string(cliff_dt));
  }
}

void TestBuildRigFramesGlitchFilteringAndMotionStats() {
  auto make_rig_scene = [](const std::vector<double>& dts) {
    Scene scene;
    scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
    ExposureKinematics kin;
    for (size_t f = 0; f < dts.size(); ++f) {
      const double t_r = 100.0 + double(f);
      const double t_l = t_r + dts[f];
      for (uint32_t cid = 0; cid < 2; ++cid) {
        Exposure exp;
        exp.id = uint32_t(scene.images.size());
        exp.camera = cid;
        exp.frame = int(f);
        exp.week = 2400;
        exp.seconds = cid == 0 ? t_l : t_r;
        exp.pose_seconds = exp.seconds;
        scene.images.push_back(exp);

        kin.body_rotation.push_back(Eigen::Quaterniond::Identity());
        kin.body_position.emplace_back(double(f), 0.0, 0.0);
        kin.velocity.emplace_back(1.0, 0.0, 0.0);
        kin.omega_world.push_back(Eigen::Vector3d::Zero());
        kin.lever_arm.push_back(Eigen::Vector3d::Zero());
      }
    }
    return std::pair{scene, kin};
  };

  // 1. Synchronous rig with isolated 4 ms and 350 ms timestamp glitches must stay synchronous.
  std::vector<double> sync_dts(15, 0.0);
  sync_dts[3] = 0.004;
  sync_dts[11] = 0.350;
  {
    const auto [scene, kin] = make_rig_scene(sync_dts);
    std::string mode;
    const auto frames = BuildRigFrames(scene, kin, false, mode);
    Require(mode == "synchronous" && frames.size() == 13,
            "Synchronous rig must filter isolated >2ms/>0.2s glitches, got mode=" + mode +
                " count=" + std::to_string(frames.size()));
  }

  // 2. Asynchronous rig (60 ms offset) with an isolated 400 ms glitch must stay asynchronous.
  std::vector<double> async_dts(15, 0.060);
  async_dts[7] = 0.400;
  {
    const auto [scene, kin] = make_rig_scene(async_dts);
    std::string mode;
    const auto frames = BuildRigFrames(scene, kin, true, mode);
    Require(mode == "asynchronous" && frames.size() == 14,
            "Asynchronous rig must filter isolated >0.2s glitch before rejection, got mode=" + mode +
                " count=" + std::to_string(frames.size()));
  }

  // 2b. Bent-SLAM invariance: asynchronous rig on a 2.6 m drifted segment with 6 deg body rotation
  //     and 4 cm camera lever arm must recover exact rig extrinsic with zero phantom lever arm.
  {
    Scene scene;
    scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
    Reconstruction model;
    model.cameras = scene.cameras;
    ExposureKinematics kin;
    const Eigen::Vector3d r_body_l(0.03, -0.02, 0.025);
    const Eigen::Vector3d r_body_r(-0.04, 0.01, -0.045);
    const Eigen::Quaterniond q_cb_l(
        Eigen::AngleAxisd(0.35, Eigen::Vector3d(0.1, 0.9, -0.2).normalized()));
    const Eigen::Quaterniond q_cb_r(
        Eigen::AngleAxisd(-0.85, Eigen::Vector3d(-0.2, 0.8, 0.4).normalized()));
    const Eigen::Quaterniond gt_q_ext = (q_cb_r * q_cb_l.conjugate()).normalized();
    const Eigen::Vector3d gt_t_ext = q_cb_r * (r_body_l - r_body_r);

    for (size_t f = 0; f < 16; ++f) {
      const double t_r = 200.0 + double(f) * 0.8;
      const double t_l = t_r + 0.065;
      const Eigen::Quaterniond q_wb_r(
          Eigen::AngleAxisd(0.15 * double(f), Eigen::Vector3d::UnitZ()));
      // Large 6 deg yaw rotation during the 65 ms async gap.
      const Eigen::Quaterniond q_wb_l(
          (Eigen::AngleAxisd(6.0 * Pi / 180.0, Eigen::Vector3d::UnitZ()) * q_wb_r).normalized());
      const Eigen::Vector3d p_b_r(double(f) * 0.8, 0.5 * std::sin(double(f)), 0.0);
      const Eigen::Vector3d p_b_l = p_b_r + Eigen::Vector3d(0.05, -0.02, 0.005);
      // Local bent-SLAM translation drift of 2.6 m on the second half of the trajectory.
      const Eigen::Vector3d slam_drift =
          f >= 8 ? Eigen::Vector3d(-0.4, 2.55, -0.45) : Eigen::Vector3d::Zero();
      for (uint32_t cid = 0; cid < 2; ++cid) {
        Exposure exp;
        exp.id = uint32_t(scene.images.size());
        exp.camera = cid;
        exp.frame = int(f);
        exp.week = 2400;
        exp.seconds = cid == 0 ? t_l : t_r;
        exp.pose_seconds = exp.seconds;
        scene.images.push_back(exp);

        const Eigen::Quaterniond& q_wb = cid == 0 ? q_wb_l : q_wb_r;
        const Eigen::Vector3d& p_b = cid == 0 ? p_b_l : p_b_r;
        const Eigen::Vector3d& r_b = cid == 0 ? r_body_l : r_body_r;
        const Eigen::Quaterniond& q_cb = cid == 0 ? q_cb_l : q_cb_r;
        const Eigen::Vector3d lev_w = q_wb * r_b;
        const Eigen::Vector3d cam_c = p_b + lev_w + slam_drift;
        const Eigen::Quaterniond q_cw = (q_cb * q_wb.conjugate()).normalized();

        ModelImage im;
        im.camera = cid;
        im.registered = true;
        im.pose.Set(q_cw, -(q_cw * cam_c));
        model.images.push_back(im);

        kin.body_rotation.push_back(q_wb);
        kin.body_position.push_back(p_b);
        kin.lever_arm.push_back(lev_w);
        kin.velocity.emplace_back(0.8, 0.0, 0.0);
        kin.omega_world.push_back(Eigen::Vector3d::Zero());
      }
    }
    std::string mode;
    const auto frames = BuildRigFrames(scene, kin, true, mode);
    Require(mode == "asynchronous" && frames.size() == 16,
            "Bent-SLAM async BuildRigFrames failed");
    Pose solved_rig;
    Require(RigExtrinsic(model, frames, solved_rig),
            "Bent-SLAM async RigExtrinsic failed");
    RequireNearScalar(solved_rig.Rotation().angularDistance(gt_q_ext), 0.0, 1e-10,
                      "Bent-SLAM async RigExtrinsic rotation mismatch");
    RequireNear(solved_rig.Translation(), gt_t_ext, 1e-10,
                "Bent-SLAM async RigExtrinsic translation mismatch");
    // Verify zero phantom lever-arm prediction error (both L->R and R->L) and RigLink BA recovery
    // on the 2.6 m drifted 6 deg turning frame with non-zero 4 cm lever arm.
    const auto& drifted_f = frames[12];
    const Pose pred_r =
        PredictCompanionPose(model.images[drifted_f.left].pose, solved_rig, drifted_f, true);
    RequireNear(pred_r.Center(), model.images[drifted_f.right].pose.Center(), 1e-10,
                "Bent-SLAM async PredictCompanionPose (L->R) injected phantom lever-arm error");
    const Pose pred_l =
        PredictCompanionPose(model.images[drifted_f.right].pose, solved_rig, drifted_f, false);
    RequireNear(pred_l.Center(), model.images[drifted_f.left].pose.Center(), 1e-10,
                "Bent-SLAM async PredictCompanionPose (R->L) injected phantom lever-arm error");
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> ux(-2.0, 14.0), uy(-3.0, 6.0), uz(-2.0, 6.0);
    for (int k = 0; k < 120; ++k) {
      ModelPoint pt;
      pt.xyz = Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
      for (uint32_t i = 0; i < model.images.size(); ++i) {
        if (i == drifted_f.right)
          continue;
        const Eigen::Vector3d v = model.images[i].pose.Apply(pt.xyz);
        if (v.z() <= 1.0)
          continue;
        const Eigen::Vector2d px = model.cameras[model.images[i].camera].Project(v);
        if (px.x() >= 200 && px.x() <= 3400 && px.y() >= 200 && px.y() <= 3400) {
          const uint32_t fid = uint32_t(model.images[i].pixels.size());
          model.images[i].pixels.push_back(px);
          model.images[i].points.push_back(model.points.size());
          pt.track.push_back({i, fid});
        }
      }
      if (pt.track.size() >= 3)
        model.points.push_back(std::move(pt));
      else
        for (const auto& o : pt.track)
          model.images[o.image].points.pop_back(), model.images[o.image].pixels.pop_back();
    }
    const Eigen::Vector3d gt_drifted_r_c = model.images[drifted_f.right].pose.Center();
    const Eigen::Quaterniond gt_drifted_r_q = model.images[drifted_f.right].pose.Rotation();
    const Eigen::Vector3d pert_r_c = gt_drifted_r_c + Eigen::Vector3d(0.03, -0.02, 0.01);
    model.images[drifted_f.right].pose.Set(gt_drifted_r_q, -(gt_drifted_r_q * pert_r_c));
    std::set<uint64_t> all_pts;
    for (uint64_t pid = 0; pid < model.points.size(); ++pid)
      all_pts.insert(pid);
    const std::set<uint32_t> only_drifted_r = {drifted_f.right};
    OptimizationOptions ba_opt;
    ba_opt.workers = 2;
    ba_opt.iterations = 50;
    ba_opt.function_tolerance = 1e-12;
    ba_opt.variable_images = only_drifted_r;
    ba_opt.selected_points = all_pts;
    ba_opt.fixed_points = all_pts;
    ba_opt.frames = frames;
    ba_opt.fixed_rig_and_readout = true;
    const Json opt = Optimize(model, scene.cameras, "fixed", ba_opt);
    Require(opt.at("converged").get<bool>(), "Bent-SLAM RigLink BA did not converge");
    RequireNear(model.images[drifted_f.right].pose.Center(), gt_drifted_r_c, 1e-4,
                "Bent-SLAM RigLink BA failed to pull drifted turning frame back without phantom error");
  }

  // 3. MotionStats: 0.15 rad passes under 0.25 rad bound; 1 outlier frame in 25 passes; 2 fails;
  //    pegged readout_s fails.
  Reconstruction m;
  m.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  m.images.resize(25);
  ShutterMotion mot;
  mot.rotation.assign(25, Eigen::Vector3d(0.0, 0.15, 0.0));
  mot.velocity.assign(25, Eigen::Vector3d(1.0, 0.0, 0.0));
  mot.readout = {0.030, 0.030};
  for (uint32_t i = 0; i < 25; ++i) {
    m.images[i].camera = i % 2;
    m.images[i].registered = true;
  }
  std::vector<double> rot, trans;
  Require(MotionStats(m, mot, rot, trans),
          "MotionStats must accept 0.15 rad handheld turns under ShutterRotationBound=0.25");
  mot.rotation[0] = Eigen::Vector3d(0.0, ShutterRotationBound, 0.0);
  Require(MotionStats(m, mot, rot, trans),
          "Single bound-hitting frame out of 25 should not veto rolling shutter for whole scene");
  mot.rotation[1] = Eigen::Vector3d(0.0, ShutterRotationBound, 0.0);
  Require(!MotionStats(m, mot, rot, trans),
          "Multiple bound-hitting frames (>1%) must still fail MotionStats");
  mot.rotation[0].setZero();
  mot.rotation[1].setZero();
  mot.readout[0] = ShutterReadoutBound;
  Require(!MotionStats(m, mot, rot, trans), "Pegged readout_s must fail MotionStats");
}

void TestGuidedRegisterStalledGrowsPointsAndCenters() {
  TempDirGuard tmp("guided_register_stalled_grow");
  Scene scene;
  scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  Reconstruction m;
  m.cameras = scene.cameras;

  // 4 images along X axis: images 0,1 registered, images 2,3 stalled and rescued in one call.
  const std::array<Eigen::Vector3d, 4> cam_centers = {
      Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(1.5, 0.0, 0.0),
      Eigen::Vector3d(3.0, 0.0, 0.0), Eigen::Vector3d(4.5, 0.0, 0.0)};
  scene.images.resize(4);
  m.images.resize(4);
  for (uint32_t i = 0; i < 4; ++i) {
    scene.images[i].id = i;
    scene.images[i].camera = 0;
    scene.images[i].frame = int(i);
    scene.images[i].name = "L/img_" + std::to_string(i) + ".JPG";
    scene.images[i].week = 2400;
    scene.images[i].seconds = 100.0 + double(i);
    scene.images[i].pose_seconds = 100.0 + double(i);
    m.images[i].camera = 0;
    m.images[i].registered = (i < 2);
    if (i < 2)
      m.images[i].pose.Set(Eigen::Quaterniond::Identity(), -cam_centers[i]);
  }

  // Generate 48 base 3D points (observed by 0,1 and visible to 2,3) plus 12 extra 3D points
  // (linked via tracks between 0, 2, 3 so registering image 2 triggers AddPoint growing m.points!).
  const auto& cam = m.cameras[0];
  std::vector<Eigen::Vector3d> base_pts, extra_pts;
  for (int gx = 0; gx < 8; ++gx)
    for (int gy = 0; gy < 6; ++gy)
      base_pts.emplace_back(-3.0 + 1.5 * gx, -4.5 + 1.8 * gy, 4.5 + 0.3 * ((gx + gy) % 3));
  for (int k = 0; k < 12; ++k)
    extra_pts.emplace_back(0.5 + 0.4 * k, -1.2 + 0.22 * k, 4.8 + 0.2 * (k % 3));

  auto make_unit_desc = [](uint32_t seed) {
    std::mt19937 g(seed * 2654435761u ^ 0x1234567u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::array<float, 256> d{};
    float n2 = 0.f;
    for (float& v : d) {
      v = nd(g);
      n2 += v * v;
    }
    const float inv = 1.f / std::sqrt(std::max(n2, 1e-12f));
    for (float& v : d)
      v *= inv;
    return d;
  };

  std::array<FeatureSet, 4> fsets;
  FeatureColors colors(4);
  for (uint32_t i = 0; i < 4; ++i) {
    fsets[i].image = i;
    fsets[i].dimension = 256;
  }
  auto add_feat = [&](uint32_t img, const Eigen::Vector2d& px, const std::array<float, 256>& d) {
    const uint32_t fid = uint32_t(fsets[img].pixels.size());
    fsets[img].pixels.push_back({float(px.x()), float(px.y())});
    fsets[img].normalized.push_back({0.f, 0.f});
    fsets[img].scores.push_back(1.f);
    fsets[img].descriptors.insert(fsets[img].descriptors.end(), d.begin(), d.end());
    fsets[img].colors.push_back({120, 140, 160});
    m.images[img].pixels.push_back(px);
    m.images[img].points.push_back(NoPoint);
    colors[img].push_back({120, 140, 160});
    return fid;
  };

  for (size_t p = 0; p < base_pts.size(); ++p) {
    const auto desc = make_unit_desc(uint32_t(100 + p));
    ModelPoint mp;
    mp.xyz = base_pts[p];
    const uint64_t pid = uint64_t(m.points.size());
    for (uint32_t i = 0; i < 4; ++i) {
      const Eigen::Vector2d px = cam.Project(base_pts[p] - cam_centers[i]);
      const uint32_t fid = add_feat(i, px, desc);
      if (i < 2) {
        mp.track.push_back({i, fid});
        m.images[i].points[fid] = pid;
      }
    }
    m.points.push_back(std::move(mp));
  }

  // Extra tracks connecting image 0, image 2, and image 3 via verified pair (0, 2) so AddPoint
  // appends new points into m.points right after image 2 registers.
  std::vector<Pair> pairs;
  Pair p02{0, 2};
  for (size_t k = 0; k < extra_pts.size(); ++k) {
    const auto desc = make_unit_desc(uint32_t(1000 + k));
    const uint32_t f0 = add_feat(0, cam.Project(extra_pts[k] - cam_centers[0]), desc);
    const uint32_t f2 = add_feat(2, cam.Project(extra_pts[k] - cam_centers[2]), desc);
    (void)add_feat(3, cam.Project(extra_pts[k] - cam_centers[3]), desc);
    p02.inliers.push_back({f0, f2, 0.9f});
  }
  pairs.push_back(p02);

  for (uint32_t i = 0; i < 4; ++i)
    WriteFeatures(FeaturePath(tmp.path, i), fsets[i]);

  FeatureCompaction compaction;
  compaction.Compact(m, pairs, colors);
  Tracks graph(m, pairs);
  std::vector<uint64_t> points(graph.tracks.size(), NoPoint);
  std::vector<std::vector<size_t>> adjacency(4);
  adjacency[0].push_back(0);
  adjacency[2].push_back(0);
  std::vector<Eigen::Vector3d> positions(cam_centers.begin(), cam_centers.end());

  ImuPriorContext imu;
  imu.available = true;
  imu.body_rotation.assign(4, Eigen::Quaterniond::Identity());
  imu.boresight = {Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
  imu.verified = {true, false};
  imu.source = {"navigation", "none"};

  const size_t points_before = m.points.size();
  std::set<uint32_t> recent;
  size_t attempted = 0;
  const size_t rescued = GuidedRegisterStalled(tmp.path, scene, m, pairs, adjacency, positions, imu,
                                               compaction, colors, graph, points, recent, attempted);
  Require(rescued == 2 && m.images[2].registered && m.images[3].registered,
          "GuidedRegisterStalled must rescue both stalled images safely, rescued=" +
              std::to_string(rescued));
  Require(m.points.size() > points_before,
          "Fixture must grow m.points during loop to exercise pid_seen resizing");
  RequireNear(m.images[2].pose.Center(), cam_centers[2], 1e-2, "Rescued image 2 center mismatch");
  RequireNear(m.images[3].pose.Center(), cam_centers[3], 1e-2, "Rescued image 3 center mismatch");
}

void TestLasPlyPreservesWarpedBoundsBeyondHeader() {
  TempDirGuard tmp("las_ply_warped_bounds");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0), scale(0.001, 0.001, 0.001);

  // Raw LAS header spans X in [-1, 1], Y in [-1, 1], Z in [3, 4].
  std::vector<LasPoint> raw_records;
  for (int ix = -4; ix <= 4; ++ix)
    for (int iy = -4; iy <= 4; ++iy) {
      LasPoint p;
      p.raw = {ix * 250, iy * 250, 3500};
      p.rgb = {30000, 30000, 30000};
      raw_records.push_back(p);
    }
  const fs::path las_path = tmp.path / "raw.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, raw_records);
  const LasHeader hdr = ReadLasHeader(las_path);

  // Simulate LasDriftWarp displacing points by +0.60 m along +X (pushing outer points to X = 1.60 m,
  // well beyond raw hdr.upper.x = 1.00 m).
  LasReachData reach;
  reach.coordinates_file = tmp.path / "coords.cache";
  reach.rgb_file = tmp.path / "rgb.cache";
  reach.source_metadata = FileMetadata(las_path);
  reach.total_records = hdr.count;
  reach.kept_count = raw_records.size();
  reach.has_rgb = true;
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(INFINITY);
  Eigen::Vector3d hi = Eigen::Vector3d::Constant(-INFINITY);
  {
    std::ofstream c_out(reach.coordinates_file, std::ios::binary);
    std::ofstream r_out(reach.rgb_file, std::ios::binary);
    for (const auto& r : raw_records) {
      LasPoint warped = r;
      warped.raw[0] += 600;  // +0.60 m shift
      const Eigen::Vector3d w = LasCoordinates(hdr, warped);
      lo = lo.cwiseMin(w);
      hi = hi.cwiseMax(w);
      c_out.write(reinterpret_cast<const char*>(warped.raw.data()), 3 * sizeof(int32_t));
      r_out.write(reinterpret_cast<const char*>(warped.rgb.data()), 3 * sizeof(uint16_t));
    }
  }
  reach.bounds_lower = lo;
  reach.bounds_upper = hi;
  reach.has_bounds = true;

  Reconstruction model;
  model.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  model.images.resize(1);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());

  std::vector<uint8_t> buf;
  const Json rep = ExportLasPly(las_path, hdr, tmp.path / "warped.ply", 0.25, &model, {}, {},
                                &reach, 2, &buf);
  Require(rep.at("points").get<uint64_t>() == raw_records.size(),
          "Warped points pushed beyond unwarped LAS header AABB must not be silently clipped, got " +
              std::to_string(rep.at("points").get<uint64_t>()) + "/" +
              std::to_string(raw_records.size()));
  // Verify at least one exported PLY vertex sits at X > 1.5 m (outside hdr.upper.x = 1.0 m).
  float max_x = -1e9f;
  for (size_t i = 0; i < buf.size(); i += 27) {
    float x = 0.f;
    std::memcpy(&x, buf.data() + i, sizeof(float));
    max_x = std::max(max_x, x);
  }
  Require(max_x > 1.5f, "Exported PLY must preserve warped vertices past original header max_x=1.0");
}

void TestSmoothWbChannelTridiagonalMatchesDense() {
  using namespace photometric_internal;
  Reconstruction model;
  model.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  const size_t n = 120;
  model.images.resize(n);
  std::vector<uint32_t> written(n);
  std::vector<double> seconds(n), raw_offset(n);
  std::vector<int> obs_counts(n);
  std::mt19937 rng(4242u);
  std::normal_distribution<double> noise(0.0, 0.25);
  for (size_t i = 0; i < n; ++i) {
    written[i] = uint32_t(i);
    model.images[i].camera = uint32_t(i % 2);
    model.images[i].registered = true;
    // Include gaps > kWbSmoothMaxDtS (2.5 s) and large step jumps to exercise Huber IRLS.
    seconds[i] = double(i / 2) * 0.8 + (i >= 60 ? 10.0 : 0.0);
    raw_offset[i] = (i >= 40 && i < 80 ? 0.55 : -0.20) + noise(rng);
    obs_counts[i] = int(5 + (i * 17) % 140);
  }
  const std::vector<double> fast = SmoothWbChannel(model, written, seconds, raw_offset, obs_counts);

  // Reference dense Eigen::MatrixXd::ldlt() implementation.
  std::vector<double> dense = raw_offset;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<size_t> seq;
    for (size_t s = 0; s < n; ++s)
      if (model.images[written[s]].camera == cid)
        seq.push_back(s);
    std::sort(seq.begin(), seq.end(), [&](size_t a, size_t b) {
      const double sa = seconds[written[a]], sb = seconds[written[b]];
      if (sa != sb)
        return sa < sb;
      return written[a] != written[b] ? written[a] < written[b] : a < b;
    });
    const int k = int(seq.size());
    std::vector<double> hw(size_t(std::max(0, k - 1)), 1.0);
    std::vector<double> cur(size_t(k), 0.0);
    for (int iter = 0; iter < kWbSmoothIters; ++iter) {
      Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(k, k);
      Eigen::VectorXd rhs = Eigen::VectorXd::Zero(k);
      for (int i = 0; i < k; ++i) {
        const size_t s = seq[size_t(i)];
        const double dw = std::min(double(obs_counts[s]), 100.0);
        mat(i, i) += dw + kWbGlobalPrior;
        rhs[i] += dw * raw_offset[s];
        if (i + 1 < k) {
          const double dt = std::abs(seconds[written[seq[size_t(i + 1)]]] - seconds[written[s]]);
          if (dt <= kWbSmoothMaxDtS) {
            const double sw = kWbSmoothWeight * hw[size_t(i)];
            mat(i, i) += sw;
            mat(i + 1, i + 1) += sw;
            mat(i, i + 1) -= sw;
            mat(i + 1, i) -= sw;
          }
        }
      }
      const Eigen::VectorXd sol = mat.ldlt().solve(rhs);
      for (int i = 0; i < k; ++i)
        cur[size_t(i)] = std::clamp(sol[i], -kWbMaxAbsEv, kWbMaxAbsEv);
      for (int i = 0; i + 1 < k; ++i) {
        const double diff = std::abs(cur[size_t(i)] - cur[size_t(i + 1)]);
        hw[size_t(i)] =
            diff < kWbSmoothHuberEv ? 1.0 : kWbSmoothHuberEv / std::max(diff, 1e-6);
      }
    }
    for (int i = 0; i < k; ++i)
      dense[seq[size_t(i)]] = cur[size_t(i)];
  }
  double max_diff = 0.0;
  for (size_t i = 0; i < n; ++i)
    max_diff = std::max(max_diff, std::abs(fast[i] - dense[i]));
  Require(max_diff < 1e-12, "Thomas tridiagonal WB smoother drifted from dense LDLT: max_diff=" +
                                std::to_string(max_diff));
}

void TestOptimizationRelativeNavAndCauchyGlobalAnchor() {
  const Camera cam = MakeFisheyeCamera(0);
  Scene scene;
  scene.cameras = {cam, cam};
  Reconstruction model;
  model.cameras = scene.cameras;

  const uint32_t n_images = 12;
  scene.images.resize(n_images);
  model.images.resize(n_images);
  std::vector<Eigen::Vector3d> c_true(n_images), nav(n_images);
  const Eigen::Vector3d jump(0.80, 0.0, 0.0);
  // Start optical model with a 3% global scale perturbation so BA must recover metric scale from
  // relative nav displacement without bending across the +0.80 m jump between images 5 and 6.
  constexpr double kInitScale = 1.03;
  for (uint32_t i = 0; i < n_images; ++i) {
    scene.images[i].id = i;
    scene.images[i].camera = 0;
    scene.images[i].week = 2400;
    scene.images[i].seconds = 100.0 + double(i);
    scene.images[i].name = "L/chain_" + std::to_string(i) + "-L.JPG";
    c_true[i] = Eigen::Vector3d(double(i) * 0.6, 0.12 * double(i % 2), 0.0);
    nav[i] = (i < 6) ? c_true[i] : (c_true[i] + jump);
    model.images[i].camera = 0;
    model.images[i].registered = true;
    const Eigen::Vector3d c_init = c_true[i] * kInitScale;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c_init);
  }
  for (int ix = -1; ix <= 10; ++ix) {
    for (int iy = -2; iy <= 2; ++iy) {
      const Eigen::Vector3d pt_true(double(ix) * 0.65, double(iy) * 0.55,
                                    3.6 + 0.5 * double((ix + iy + 20) % 3));
      ModelPoint pt;
      pt.xyz = pt_true * kInitScale;
      for (uint32_t i = 0; i < n_images; ++i) {
        const Eigen::Vector3d v = pt_true - c_true[i];
        if (v.z() <= 0.5)
          continue;
        const Eigen::Vector2d px = cam.Project(v);
        if (px.x() < 0.0 || px.x() >= cam.width || px.y() < 0.0 || px.y() >= cam.height)
          continue;
        const uint32_t f = uint32_t(model.images[i].pixels.size());
        model.images[i].pixels.push_back(px);
        model.images[i].points.push_back(NoPoint);
        pt.track.push_back({i, f});
      }
      if (pt.track.size() >= 4)
        model.points.push_back(std::move(pt));
    }
  }
  model.RebuildReferences();

  const auto rel_pos = BuildRelativePositionPriors(scene, model, nav);
  Require(rel_pos.size() == n_images - 1,
          "Expected 11 consecutive relative position priors, got " +
              std::to_string(rel_pos.size()));
  OptimizationOptions ba_opt;
  ba_opt.workers = 2;
  ba_opt.iterations = 100;
  ba_opt.navigation = nav;
  ba_opt.relative_positions = rel_pos;
  const Json rep = Optimize(model, scene.cameras, "fixed", ba_opt);
  Require(rep.at("relative_position_priors").get<size_t>() == n_images - 1,
          "Optimize must report all relative position priors");

  double max_reproj = 0.0;
  for (const auto& pt : model.points)
    if (!pt.track.empty())
      max_reproj = std::max(max_reproj, model.PointError(pt));
  Require(max_reproj < 0.5,
          "Optically rigid chain must not be bent by +0.80 m global nav jump, max_reproj=" +
              std::to_string(max_reproj));

  for (uint32_t i = 0; i + 1 < n_images; ++i) {
    const Eigen::Vector3d step = model.images[i + 1].pose.Center() - model.images[i].pose.Center();
    const Eigen::Vector3d truth = c_true[i + 1] - c_true[i];
    const double err = (step - truth).norm();
    const double tol = (i == 5) ? 0.035 : 0.015;
    Require(err < tol, "Step " + std::to_string(i) + "->" + std::to_string(i + 1) +
                           " deviated from true metric baseline: err=" + std::to_string(err));
  }
}

void TestSfmLocalNavigationTargetTracksSmoothDrift() {
  const Camera cam = MakeFisheyeCamera(0);
  Scene scene;
  scene.cameras = {cam, cam};
  Reconstruction model;
  model.cameras = scene.cameras;

  const uint32_t n = 5;
  scene.images.resize(n);
  model.images.resize(n);
  std::vector<Eigen::Vector3d> nav(n);
  const Eigen::Vector3d drift(0.60, -0.20, 0.05);
  for (uint32_t i = 0; i < n; ++i) {
    scene.images[i].id = i;
    scene.images[i].camera = 0;
    scene.images[i].week = 2400;
    scene.images[i].seconds = 200.0 + double(i);
    nav[i] = Eigen::Vector3d(double(i) * 0.8, 0.0, 0.0);
    model.images[i].camera = 0;
    model.images[i].registered = (i < 3);
    if (i < 3) {
      const Eigen::Vector3d c = nav[i] + drift;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c);
    }
  }
  std::vector<Pair> pairs;
  std::vector<std::vector<size_t>> adj(n);
  for (uint32_t reg : {1u, 2u}) {
    Pair pr;
    pr.a = reg;
    pr.b = 3;
    const size_t pidx = pairs.size();
    pairs.push_back(pr);
    adj[reg].push_back(pidx);
    adj[3].push_back(pidx);
  }

  // Case A: Co-visible neighbors carry coherent +0.60 m smooth drift -> target tracks drift.
  Eigen::Vector3d off = Eigen::Vector3d::Zero();
  const Eigen::Vector3d t3 = LocalNavigationTarget(scene, model, pairs, adj[3], nav, 3, &off);
  Require((off - drift).norm() < 1e-9 && (t3 - (nav[3] + drift)).norm() < 1e-9,
          "LocalNavigationTarget must track coherent co-visible neighbor drift");

  // Case A2: Unpaired image 4 falls back to spatio-temporal neighbors (<= 12 m / 12 s).
  const Eigen::Vector3d t4 = LocalNavigationTarget(scene, model, pairs, adj[4], nav, 4, &off);
  Require((off - drift).norm() < 1e-9 && (t4 - (nav[4] + drift)).norm() < 1e-9,
          "LocalNavigationTarget must fall back to spatio-temporal neighbors when unpaired");

  // Case B: Neighbors have zero drift -> single-step nav jump at image 3 is NOT absorbed.
  for (uint32_t i = 0; i < 3; ++i)
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -nav[i]);
  const Eigen::Vector3d nav_jump_target =
      LocalNavigationTarget(scene, model, pairs, adj[3], nav, 3, &off);
  Require(off.norm() < 1e-9 && (nav_jump_target - nav[3]).norm() < 1e-9,
          "Zero-drift neighbors must keep LocalNavigationTarget anchored at raw nav[id]");

  // Case C: Wild > 5 m neighbor offset is rejected by the 5.0 m sanity cap.
  const Eigen::Vector3d wild(8.0, 0.0, 0.0);
  for (uint32_t i = 0; i < 3; ++i)
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -(nav[i] + wild));
  const Eigen::Vector3d capped = LocalNavigationTarget(scene, model, pairs, adj[3], nav, 3, &off);
  Require(off.norm() < 1e-9 && (capped - nav[3]).norm() < 1e-9,
          "LocalNavigationTarget must reject > 5 m neighbor drift offsets");
}

void TestAlignmentThinWallCoarseVoxelAndDriftAwareCleanup() {
  TempDirGuard tmp("thin_wall_coarse_and_drift_cleanup");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& p) {
    return std::array<int32_t, 3>{int32_t(std::llround(p.x() / scale.x())),
                                  int32_t(std::llround(p.y() / scale.y())),
                                  int32_t(std::llround(p.z() / scale.z()))};
  };

  // Part 1: Sparser 12 cm two-sided thin wall (5 cm / 8 cm grids) + 3D volumetric clutter.
  {
    std::vector<LasPoint> records;
    for (int ix = -40; ix <= 40; ++ix) {
      for (int iz = 0; iz <= 60; ++iz) {
        LasPoint p{};
        p.raw = to_raw({0.05 * ix, 0.0, 0.05 * iz});
        p.classification = 2;
        records.push_back(p);
      }
    }
    for (int ix = -25; ix <= 25; ++ix) {
      for (int iz = 0; iz <= 38; ++iz) {
        LasPoint p{};
        p.raw = to_raw({0.08 * ix, -0.12, 0.08 * iz});
        p.classification = 2;
        records.push_back(p);
      }
    }
    uint64_t rng = 0x517cc1b727220a95ULL;
    auto next_u = [&]() {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      return double((rng * 0x2545f4914f6cdd1dULL) >> 11) * (1.0 / double(1ULL << 53));
    };
    for (int i = 0; i < 4000; ++i) {
      LasPoint p{};
      p.raw = to_raw({4.0 + 1.5 * next_u(), -0.75 + 1.5 * next_u(), 0.2 + 1.5 * next_u()});
      p.classification = 2;
      records.push_back(p);
    }
    const fs::path las_path = tmp.path / "sparse_thin_wall.las";
    WriteSyntheticLas12Format2(las_path, origin, scale, records);
    const fs::path nav_path = tmp.path / "pos1.txt";
    const fs::path enh_path = tmp.path / "enh1.txt";
    {
      std::ofstream fn(nav_path), fe(enh_path);
      fn << std::fixed << std::setprecision(6);
      fe << std::fixed << std::setprecision(6);
      const std::array<Eigen::Vector3d, 4> pts{{Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(10, 0, 0),
                                                Eigen::Vector3d(10, 10, 0),
                                                Eigen::Vector3d(0, 10, 5)}};
      for (size_t i = 0; i < pts.size(); ++i) {
        fn << "2400 " << (100.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' '
           << (pts[i].y() + 1e3) << ' ' << (pts[i].z() + 1e3) << '\n';
        fe << "2400 " << (100.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
           << pts[i].z() << '\n';
      }
    }
    Scene scene;
    scene.las = las_path;
    scene.navigation = nav_path;
    scene.enh = enh_path;
    scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
    Reconstruction model;
    model.cameras = scene.cameras;
    model.images.resize(4);
    for (uint32_t i = 0; i < 4; ++i) {
      model.images[i].camera = 0;
      model.images[i].registered = true;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0, 0, -1.0));
    }
    auto add_pt = [&](const Eigen::Vector3d& xyz) {
      ModelPoint pt;
      pt.xyz = xyz;
      pt.error = 0.4;
      pt.track = {{0, 0}, {1, 0}, {2, 0}};
      model.points.push_back(std::move(pt));
    };
    const size_t n_south = 20, n_north = 20, n_clutter = 20;
    for (size_t k = 0; k < n_south; ++k)
      add_pt({-0.8 + 0.4 * double(k % 5), -0.15, 0.5 + 0.45 * double(k / 5)});
    for (size_t k = 0; k < n_north; ++k)
      add_pt({-0.8 + 0.4 * double(k % 5), 0.03, 0.5 + 0.45 * double(k / 5)});
    for (size_t k = 0; k < n_clutter; ++k)
      add_pt({4.25 + 0.25 * double(k % 5), -0.4 + 0.2 * double(k / 5), 0.5 + 0.25 * double(k / 5)});

    const auto constraints = LasPlaneConstraints(scene, model, 2, {}, 0.3);
    size_t south_ok = 0, north_ok = 0, clutter_hits = 0;
    for (const auto& c : constraints) {
      if (c.point < n_south) {
        Require(std::abs(c.normal.y()) > 0.98 && std::abs(c.center.y() - (-0.12)) < 0.02,
                "Sparse thin-wall south face must snap to y=-0.12");
        ++south_ok;
      } else if (c.point < n_south + n_north) {
        Require(std::abs(c.normal.y()) > 0.98 && std::abs(c.center.y()) < 0.02,
                "Sparse thin-wall north face must snap to y=0.0");
        ++north_ok;
      } else {
        ++clutter_hits;
      }
    }
    Require(south_ok >= 14 && north_ok >= 14,
            "Sparse thin-wall must recover coherent faces on both sides, got south=" +
                std::to_string(south_ok) + " north=" + std::to_string(north_ok));
    Require(clutter_hits <= 1, "3D clutter must stay rejected, got " + std::to_string(clutter_hits));
  }

  // Part 2: Drift-aware FilterSparseStructure retains optically consistent wall points shifted by
  // +18 cm coherent SLAM bend (> 10 cm max_distance) while still pruning 80 cm floating outliers.
  {
    std::vector<LasPoint> records;
    // Raw unwarped LAS wall at z = 4.00 m covering x in [-4.5, 4.5], y in [-3.5, 3.5].
    for (int ix = -90; ix <= 90; ++ix) {
      for (int iy = -70; iy <= 70; ++iy) {
        LasPoint p{};
        p.raw = to_raw({0.05 * ix, 0.05 * iy, 4.0});
        p.classification = 2;
        records.push_back(p);
      }
    }
    const fs::path las_path = tmp.path / "bent_wall.las";
    WriteSyntheticLas12Format2(las_path, origin, scale, records);
    const fs::path nav_path = tmp.path / "pos2.txt";
    const fs::path enh_path = tmp.path / "enh2.txt";
    {
      std::ofstream fn(nav_path), fe(enh_path);
      fn << std::fixed << std::setprecision(6);
      fe << std::fixed << std::setprecision(6);
      const std::array<Eigen::Vector3d, 4> pts{{Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(10, 0, 0),
                                                Eigen::Vector3d(10, 10, 0),
                                                Eigen::Vector3d(0, 10, 5)}};
      for (size_t i = 0; i < pts.size(); ++i) {
        fn << "2400 " << (300.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' '
           << (pts[i].y() + 1e3) << ' ' << (pts[i].z() + 1e3) << '\n';
        fe << "2400 " << (300.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
           << pts[i].z() << '\n';
      }
    }
    const Camera cam0 = MakeFisheyeCamera(0);
    const Camera cam1 = MakeFisheyeCamera(1);
    Scene scene;
    scene.las = las_path;
    scene.navigation = nav_path;
    scene.enh = enh_path;
    scene.cameras = {cam0, cam1};
    Reconstruction model;
    model.cameras = scene.cameras;

    const uint32_t n_imgs = 10;
    const Eigen::Vector3d coherent_drift(0.0, 0.0, 0.18);
    scene.images.resize(n_imgs);
    model.images.resize(n_imgs);
    for (uint32_t i = 0; i < n_imgs; ++i) {
      const Eigen::Vector3d nav_c(-2.25 + 0.50 * double(i), (i % 2 == 0) ? -0.35 : 0.35, 0.0);
      const Eigen::Vector3d sfm_c = nav_c + coherent_drift;
      scene.images[i].id = i;
      scene.images[i].camera = i % 2;
      scene.images[i].week = 2400;
      scene.images[i].seconds = 300.0 + double(i) * 0.5;
      scene.images[i].name = (i % 2 == 0 ? "L/w_" : "R/w_") + std::to_string(i) + ".JPG";
      scene.images[i].navigation_raw = nav_c + Eigen::Vector3d(1e3, 1e3, 1e3);
      model.images[i].camera = i % 2;
      model.images[i].registered = true;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -sfm_c);
    }

    auto add_observed_point = [&](const Eigen::Vector3d& xyz) {
      ModelPoint pt;
      pt.xyz = xyz;
      for (uint32_t i = 0; i < n_imgs; ++i) {
        const auto& c = model.cameras[model.images[i].camera];
        const Eigen::Vector3d v = model.images[i].pose.Apply(xyz);
        if (v.z() <= 0.5)
          continue;
        const Eigen::Vector2d px = c.Project(v);
        if (px.x() < 0.0 || px.x() >= c.width || px.y() < 0.0 || px.y() >= c.height)
          continue;
        const uint32_t f = uint32_t(model.images[i].pixels.size());
        model.images[i].pixels.push_back(px);
        model.images[i].points.push_back(NoPoint);
        pt.track.push_back({i, f});
      }
      pt.error = 0.0;
      model.points.push_back(std::move(pt));
    };

    // 80 optically consistent points on the bent wall (z = 4.18 m, 18 cm off raw LAS z = 4.00 m).
    for (int ix = -4; ix <= 5; ++ix)
      for (int iy = -4; iy <= 3; ++iy)
        add_observed_point({double(ix) * 0.75, double(iy) * 0.65, 4.18});
    const size_t n_wall = model.points.size();
    // 12 floating outliers at z = 3.20 m (80 cm off raw LAS and 98 cm off compensated wall).
    for (int k = 0; k < 12; ++k)
      add_observed_point({-1.5 + 0.5 * double(k % 6), (k < 6) ? -0.8 : 0.8, 3.20});
    model.RebuildReferences();

    AlignmentLimits limits;
    limits.median_m = 0.10;
    limits.p90_m = 0.20;
    const Json rep = FilterSparseStructure(scene, model, limits);

    size_t kept_wall = 0, kept_floaters = 0;
    for (size_t id = 0; id < model.points.size(); ++id) {
      if (model.points[id].track.empty())
        continue;
      if (id < n_wall)
        ++kept_wall;
      else
        ++kept_floaters;
    }
    Require(kept_wall >= n_wall - 2,
            "Drift-aware cleanup must retain coherently drifted wall points, kept " +
                std::to_string(kept_wall) + "/" + std::to_string(n_wall));
    Require(kept_floaters == 0,
            "Drift-aware cleanup must still remove floating outliers, kept " +
                std::to_string(kept_floaters));
    Require(rep.at("removed_images").empty(),
            "All cameras must remain registered when drifted wall points are retained");
    Require(rep.at("las_support_passes").at(0).at("drift_compensated_hits").get<size_t>() > 0,
            "Report must record drift-compensated LAS support hits");
  }
}

void TestVerificationUnitRayFivePointAndTriangulateWideFov() {
  // Part 1: FivePoint directly on spherical unit bearing rays handles extreme fisheye angles
  // up to and including theta = 90 deg (z = 0) where pinhole x/z, y/z divides by zero.
  {
    const Eigen::Matrix3d R_true =
        (Eigen::AngleAxisd(0.07, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.31, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
    const Eigen::Vector3d t_true = Eigen::Vector3d(0.70, -0.35, 0.62).normalized();
    Eigen::Matrix3d E_true = SkewSymmetric(t_true) * R_true;
    E_true /= E_true.norm();

    // Five non-coplanar 3D points in camera A's frame, including one strictly on z = 0 (90 deg)
    // and others at 78-86 deg FOV.
    const std::array<Eigen::Vector3d, 5> pts_a{{
        Eigen::Vector3d(2.5, 0.4, 0.0),      // theta = 90.0 deg (z = 0!)
        Eigen::Vector3d(-3.0, 1.2, 0.25),    // theta = 85.6 deg
        Eigen::Vector3d(1.8, -2.6, 0.45),    // theta = 82.0 deg
        Eigen::Vector3d(-1.5, -2.2, 0.55),   // theta = 78.4 deg
        Eigen::Vector3d(0.9, 1.9, 1.1),      // interior ray for non-coplanarity
    }};
    std::array<Eigen::Vector3d, 5> ra, rb;
    for (size_t k = 0; k < 5; ++k) {
      ra[k] = pts_a[k].normalized();
      rb[k] = (R_true * pts_a[k] + t_true).normalized();
    }
    const auto solutions = FivePoint(ra, rb);
    Require(!solutions.empty(), "Unit-ray FivePoint must return essential matrix hypotheses");
    double best_err = INFINITY;
    for (const auto& E : solutions) {
      const Eigen::Matrix3d En = E / std::max(E.norm(), 1e-12);
      const double err = std::min((En - E_true).norm(), (En + E_true).norm());
      best_err = std::min(best_err, err);
    }
    Require(best_err < 1e-6, "Unit-ray FivePoint must recover exact E with 90-deg ray, err=" +
                                 std::to_string(best_err));
  }

  // Part 2: Inverse-range-squared weighted angular midpoint Triangulate on wide-FOV asymmetric
  // depth pair (s ~ 1 m, u ~ 10 m) recovers exact 3D point and beats unweighted midpoint under noise.
  {
    Pose a, b;
    a.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());
    const Eigen::Quaterniond qb(Eigen::AngleAxisd(-0.25, Eigen::Vector3d::UnitY()));
    const Eigen::Vector3d cb(8.0, 1.0, -5.0);
    b.Set(qb, -(qb * cb));

    // Point near camera A (range ~1.1 m, theta ~ 80 deg) and far from camera B (range ~8.7 m).
    const Eigen::Vector3d X_true(1.08, 0.15, 0.19);
    const Eigen::Vector3d ra_true = a.Apply(X_true).normalized();
    const Eigen::Vector3d rb_true = b.Apply(X_true).normalized();
    Eigen::Vector3d X_est;
    Require(Triangulate(a, b, ra_true, rb_true, X_est),
            "Triangulate must succeed for wide-FOV asymmetric-depth rays");
    RequireNear(X_est, X_true, 1e-9, "Exact wide-FOV Triangulate point mismatch");

    // Inject small out-of-epipolar-plane angular noise (0.15 deg in camera B) and compare total
    // squared angular error against naive unweighted midpoint.
    const Eigen::Vector3d epipolar_normal_w =
        (a.Rotation().conjugate() * ra_true).cross(b.Rotation().conjugate() * rb_true).normalized();
    const Eigen::Vector3d axis_in_plane_b =
        rb_true.cross(b.Rotation() * epipolar_normal_w).normalized();
    const Eigen::Vector3d rb_noisy =
        (Eigen::AngleAxisd(0.15 * Pi / 180.0, axis_in_plane_b) * rb_true).normalized();
    Eigen::Vector3d X_weighted;
    Require(Triangulate(a, b, ra_true, rb_noisy, X_weighted),
            "Triangulate must succeed with small angular noise");
    auto angular_err_sq = [&](const Eigen::Vector3d& X) {
      const double ea = std::acos(std::clamp(a.Apply(X).normalized().dot(ra_true), -1.0, 1.0));
      const double eb = std::acos(std::clamp(b.Apply(X).normalized().dot(rb_noisy), -1.0, 1.0));
      return ea * ea + eb * eb;
    };
    const Eigen::Vector3d ca = a.Center();
    const Eigen::Vector3d da = (a.Rotation().conjugate() * ra_true).normalized();
    const Eigen::Vector3d db = (b.Rotation().conjugate() * rb_noisy).normalized();
    const double dot = da.dot(db);
    const double det = 1.0 - dot * dot;
    const Eigen::Vector3d delta = cb - ca;
    const double s = (da.dot(delta) - dot * db.dot(delta)) / det;
    const double u = (dot * da.dot(delta) - db.dot(delta)) / det;
    const Eigen::Vector3d X_unweighted = 0.5 * ((ca + s * da) + (cb + u * db));
    const double err_sq_w = angular_err_sq(X_weighted);
    const double err_sq_u = angular_err_sq(X_unweighted);
    Require(err_sq_w < 0.1 * err_sq_u,
            "Inverse-range-squared Triangulate must sharply beat unweighted midpoint on ~8:1 "
            "asymmetric depth");

    // Behind-camera rays must be rejected.
    Eigen::Vector3d X_bad;
    Require(!Triangulate(a, b, -ra_true, -rb_true, X_bad),
            "Triangulate must reject negative-depth rays");
  }
}

void TestVerificationHandEyeRejectsPlanarMotionAccepts3D() {
  const Eigen::Matrix3d R_cb_true =
      (Eigen::AngleAxisd(0.61, Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(-0.22, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  const uint32_t n = 16;
  Scene scene;
  scene.images.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    scene.images[i].id = i;
    scene.images[i].camera = 0;
  }

  auto build_case = [&](double pitch_amp_deg, double roll_amp_deg, double yaw_span_rad) {
    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      const double t = double(i) / double(n - 1);
      const double yaw = t * yaw_span_rad;
      const double pitch = (pitch_amp_deg * Pi / 180.0) * std::sin(2.0 * Pi * t);
      const double roll = (roll_amp_deg * Pi / 180.0) * std::cos(3.0 * Pi * t);
      imu.body_rotation[i] = Eigen::Quaterniond(
          Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()));
    }
    std::vector<Pair> pairs;
    for (uint32_t i = 0; i + 1 < n; ++i) {
      Pair p;
      p.a = i;
      p.b = i + 1;
      const Eigen::Matrix3d B =
          (imu.body_rotation[p.b].conjugate() * imu.body_rotation[p.a]).toRotationMatrix();
      const Eigen::Matrix3d A = R_cb_true * B * R_cb_true.transpose();
      p.relative.Set(Eigen::Quaterniond(A), Eigen::Vector3d(1.0, 0.0, 0.0));
      p.inliers.resize(64);
      pairs.push_back(std::move(p));
    }
    imu.CalibrateHandEye(scene, pairs);
    return imu;
  };

  // Planar pure-yaw motion with tiny 0.25 deg wobble must be rejected (trips both eigenvalue gap
  // and secondary-axis scatter guard).
  const ImuPriorContext planar_tiny = build_case(0.25, 0.20, Pi);
  Require(!planar_tiny.verified[0],
          "CalibrateHandEye must reject nearly-planar pure-yaw motion");

  // Mild wobble with smaller yaw step (~3 deg/step): normalized 9x9 gap exceeds 1e-4, so rejection
  // specifically exercises the >= 1.5 deg secondary-axis RMS excitation guard.
  const ImuPriorContext planar_mild = build_case(0.85, 0.70, Pi * 0.25);
  Require(!planar_mild.verified[0],
          "CalibrateHandEye must reject weak-wobble motion with secondary RMS < 1.5 deg");

  // Genuine 3D handheld rotation excites all axes and must recover exact boresight.
  const ImuPriorContext full3d = build_case(12.0, 9.0, Pi);
  Require(full3d.verified[0] && full3d.source[0] == "hand_eye",
          "CalibrateHandEye must accept genuine 3D rotation excitation");
  const double boresight_err_deg = RotationAngleDeg(full3d.boresight[0].transpose() * R_cb_true);
  Require(boresight_err_deg < 0.5,
          "CalibrateHandEye must recover accurate boresight on 3D motion, err_deg=" +
              std::to_string(boresight_err_deg));
}

void TestShutterNativeRollingShutterCleanupWithoutRectification() {
  TempDirGuard tmp("rs_native_cleanup");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& p) {
    return std::array<int32_t, 3>{int32_t(std::llround(p.x() / scale.x())),
                                  int32_t(std::llround(p.y() / scale.y())),
                                  int32_t(std::llround(p.z() / scale.z()))};
  };
  std::vector<LasPoint> records;
  for (int ix = -90; ix <= 90; ++ix) {
    for (int iy = -70; iy <= 70; ++iy) {
      LasPoint p{};
      p.raw = to_raw({0.05 * ix, 0.05 * iy, 4.0});
      p.classification = 2;
      records.push_back(p);
    }
  }
  const fs::path las_path = tmp.path / "flat_wall.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const fs::path nav_path = tmp.path / "pos.txt";
  const fs::path enh_path = tmp.path / "enh.txt";
  {
    std::ofstream fn(nav_path), fe(enh_path);
    fn << std::fixed << std::setprecision(6);
    fe << std::fixed << std::setprecision(6);
    const std::array<Eigen::Vector3d, 4> pts{{Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(10, 0, 0),
                                              Eigen::Vector3d(10, 10, 0),
                                              Eigen::Vector3d(0, 10, 5)}};
    for (size_t i = 0; i < pts.size(); ++i) {
      fn << "2400 " << (400.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' '
         << (pts[i].y() + 1e3) << ' ' << (pts[i].z() + 1e3) << '\n';
      fe << "2400 " << (400.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
         << pts[i].z() << '\n';
    }
  }
  const Camera cam0 = MakeFisheyeCamera(0);
  const Camera cam1 = MakeFisheyeCamera(1);
  Scene scene;
  scene.las = las_path;
  scene.navigation = nav_path;
  scene.enh = enh_path;
  scene.cameras = {cam0, cam1};
  Reconstruction model;
  model.cameras = scene.cameras;

  // Add 10 well-supported cameras + 1 weak camera (index 10, observing only 6 wall points < 32)
  // so the fixpoint weak-image-removal -> RefineShutterPoint branch is exercised too.
  const uint32_t n_strong = 10;
  const uint32_t n_imgs = n_strong + 1;
  scene.images.resize(n_imgs);
  model.images.resize(n_imgs);
  ShutterMotion motion;
  motion.axis = 1;  // rows
  motion.readout = {0.025, 0.025};
  motion.rotation.assign(n_imgs, Eigen::Vector3d(0.0, 0.12, 0.0));
  motion.velocity.assign(n_imgs, Eigen::Vector3d(1.5, 0.0, 0.0));
  for (uint32_t i = 0; i < n_imgs; ++i) {
    const Eigen::Vector3d c(i < n_strong ? (-2.25 + 0.50 * double(i)) : 0.0,
                            (i % 2 == 0) ? -0.35 : 0.35, i < n_strong ? 0.0 : -0.20);
    scene.images[i].id = i;
    scene.images[i].camera = i % 2;
    scene.images[i].week = 2400;
    scene.images[i].seconds = 400.0 + double(i) * 0.5;
    scene.images[i].name = (i % 2 == 0 ? "L/rs_" : "R/rs_") + std::to_string(i) + ".JPG";
    scene.images[i].navigation_raw = c + Eigen::Vector3d(1e3, 1e3, 1e3);
    model.images[i].camera = i % 2;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c);
  }

  auto project_rs_exact = [&](uint32_t img_id, const Eigen::Vector3d& xyz,
                              Eigen::Vector2d& out_px) -> bool {
    const auto& im = model.images[img_id];
    const auto& cam = model.cameras[im.camera];
    const Eigen::Vector3d v_ref = im.pose.Apply(xyz);
    if (v_ref.z() <= 0.5)
      return false;
    Eigen::Vector2d px = cam.Project(v_ref);
    for (int it = 0; it < 12; ++it) {
      const double s = motion.Fraction(cam, px);
      const Eigen::Vector3d v = motion.Apply(img_id, im.camera, s, v_ref);
      if (v.z() <= 0.5)
        return false;
      px = cam.Project(v);
    }
    if (px.x() < 0.0 || px.x() >= cam.width || px.y() < 0.0 || px.y() >= cam.height)
      return false;
    out_px = px;
    return true;
  };

  auto add_rs_point = [&](const Eigen::Vector3d& xyz, bool include_weak) {
    ModelPoint pt;
    pt.xyz = xyz;
    const uint32_t limit_imgs = include_weak ? n_imgs : n_strong;
    for (uint32_t i = 0; i < limit_imgs; ++i) {
      Eigen::Vector2d px;
      if (!project_rs_exact(i, xyz, px))
        continue;
      const uint32_t f = uint32_t(model.images[i].pixels.size());
      model.images[i].pixels.push_back(px);
      model.images[i].points.push_back(NoPoint);
      pt.track.push_back({i, f});
    }
    pt.error = 0.0;
    model.points.push_back(std::move(pt));
  };

  // 80 wall points spread vertically (including strong top/bottom RS shift rows) + 10 floaters.
  // First 6 wall points are also observed by weak image 10 so dropping image 10 triggers
  // RefineShutterPoint on those 6 tracks.
  size_t wall_idx = 0;
  for (int ix = -4; ix <= 5; ++ix)
    for (int iy = -4; iy <= 3; ++iy)
      add_rs_point({double(ix) * 0.70, double(iy) * 0.75, 4.0}, wall_idx++ < 6);
  const size_t n_wall = model.points.size();
  for (int k = 0; k < 10; ++k)
    add_rs_point({-1.2 + 0.5 * double(k % 5), (k < 5) ? -0.9 : 0.9, 3.2}, false);
  model.RebuildReferences();

  // Save exact original pixels to verify cleanup never mutates them.
  std::vector<std::vector<Eigen::Vector2d>> original_pixels(n_imgs);
  for (uint32_t i = 0; i < n_imgs; ++i)
    original_pixels[i] = model.images[i].pixels;

  // Verify global-shutter filter would destroy these strong-RS points (confirming test validity).
  Reconstruction gs_copy = model;
  gs_copy.Filter(3.0, 1.5, 1, nullptr);
  size_t gs_kept_wall = 0;
  for (size_t id = 0; id < n_wall; ++id)
    gs_kept_wall += !gs_copy.points[id].track.empty();
  Require(gs_kept_wall < n_wall / 2,
          "Global-shutter filter should drop strong-RS wall points, kept " +
              std::to_string(gs_kept_wall));

  // Native rolling-shutter cleanup keeps wall points, removes floaters, drops only weak image 10
  // (refining its 6 shared tracks via RefineShutterPoint), and preserves exact pixels.
  AlignmentLimits limits;
  limits.median_m = 0.10;
  limits.p90_m = 0.20;
  const Json rep = FilterSparseStructure(scene, model, limits, {}, &motion);

  size_t rs_kept_wall = 0, rs_kept_floaters = 0;
  for (size_t id = 0; id < model.points.size(); ++id) {
    if (model.points[id].track.empty())
      continue;
    if (id < n_wall)
      ++rs_kept_wall;
    else
      ++rs_kept_floaters;
  }
  Require(rs_kept_wall >= n_wall - 2,
          "Native RS cleanup must retain valid RS wall points, kept " +
              std::to_string(rs_kept_wall) + "/" + std::to_string(n_wall));
  Require(rs_kept_floaters == 0,
          "Native RS cleanup must prune floating outliers, kept " +
              std::to_string(rs_kept_floaters));
  Require(rep.at("removed_images").size() == 1 &&
              rep.at("removed_images").at(0).at("image_index").get<uint32_t>() == n_strong,
          "Only weak image 10 must be dropped during fixpoint RS cleanup");
  Require(!model.images[n_strong].registered, "Weak image 10 must be unregistered");
  for (uint32_t i = 0; i < n_strong; ++i)
    Require(model.images[i].registered, "All strong cameras must remain registered");
  for (size_t id = 0; id < 6; ++id)
    Require(!model.points[id].track.empty() && model.points[id].error < 0.05,
            "RS tracks shrunk by weak-image removal must survive RefineShutterPoint with <0.05 px");

  for (uint32_t i = 0; i < n_imgs; ++i) {
    Require(model.images[i].pixels.size() == original_pixels[i].size(),
            "Original pixel count must remain unchanged");
    for (size_t f = 0; f < original_pixels[i].size(); ++f)
      Require(model.images[i].pixels[f] == original_pixels[i][f],
              "Native RS cleanup must not mutate original photo pixel coordinates");
  }
  const Json q = ModelQuality(model, scene, 2.0, 4.0, &motion);
  Require(q.at("passed").get<bool>() && q.at("reprojection_px").at("p90").get<double>() < 0.05,
          "ModelQuality under &motion must pass with near-zero RS error");
}

void TestAlignmentLasPlaneIndexParityAndDistanceGate() {
  TempDirGuard tmp("las_plane_index");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& p) {
    return std::array<int32_t, 3>{int32_t(std::llround(p.x() / scale.x())),
                                  int32_t(std::llround(p.y() / scale.y())),
                                  int32_t(std::llround(p.z() / scale.z()))};
  };
  std::vector<LasPoint> records;
  for (int ix = -60; ix <= 60; ++ix) {
    for (int iz = 0; iz <= 96; ++iz) {
      LasPoint p{};
      p.raw = to_raw({0.025 * ix, 0.0, 0.025 * iz});
      p.classification = 2;
      records.push_back(p);
    }
  }
  const fs::path las_path = tmp.path / "wall.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const fs::path nav_path = tmp.path / "pos.txt";
  const fs::path enh_path = tmp.path / "enh.txt";
  {
    std::ofstream fn(nav_path), fe(enh_path);
    fn << std::fixed << std::setprecision(6);
    fe << std::fixed << std::setprecision(6);
    const std::array<Eigen::Vector3d, 4> pts{{Eigen::Vector3d(0.0, 0.0, 0.0),
                                              Eigen::Vector3d(10.0, 0.0, 0.0),
                                              Eigen::Vector3d(10.0, 10.0, 0.0),
                                              Eigen::Vector3d(0.0, 10.0, 5.0)}};
    for (size_t i = 0; i < pts.size(); ++i) {
      fn << "2400 " << (100.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' ' << (pts[i].y() + 1e3)
         << ' ' << (pts[i].z() + 1e3) << '\n';
      fe << "2400 " << (100.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
         << pts[i].z() << '\n';
    }
  }
  Scene scene;
  scene.las = las_path;
  scene.navigation = nav_path;
  scene.enh = enh_path;
  scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};

  Reconstruction model;
  model.cameras = scene.cameras;
  model.images.resize(3);
  for (uint32_t i = 0; i < 3; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
  }
  auto add_pt = [&](const Eigen::Vector3d& xyz, double err, size_t views) {
    ModelPoint pt;
    pt.xyz = xyz;
    pt.error = err;
    for (size_t v = 0; v < views; ++v)
      pt.track.push_back({uint32_t(v), 0});
    model.points.push_back(std::move(pt));
  };
  add_pt({0.0, 0.04, 1.2}, 1.0, 3);  // 0: 4 cm, valid
  add_pt({0.3, 0.16, 1.2}, 1.0, 3);  // 1: 16 cm, inside 0.30 m but outside 0.10 m
  add_pt({0.6, 0.04, 1.2}, 3.5, 3);  // 2: error > 3.0 px
  add_pt({0.9, 0.04, 1.2}, 0.5, 2);  // 3: track size < 3
  add_pt({std::numeric_limits<double>::quiet_NaN(), 0.0, 1.2}, 0.1, 3);  // 4: nonfinite xyz

  auto expect_invalid_arg = [](auto&& fn, const std::string& msg) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Require(threw, msg);
  };
  auto expect_out_of_range = [](auto&& fn, const std::string& msg) {
    bool threw = false;
    try {
      fn();
    } catch (const std::out_of_range&) {
      threw = true;
    }
    Require(threw, msg);
  };

  LasPlaneIndex empty_index;
  Require(!empty_index, "Default LasPlaneIndex must be empty");
  expect_invalid_arg([&] { (void)LasPlaneConstraints(empty_index, model, 0.30, 3.0); },
                     "Querying empty LasPlaneIndex must throw std::invalid_argument");
  expect_invalid_arg([&] { (void)LasPlaneConstraintsForPoints(empty_index, model, {0}, 0.30); },
                     "LasPlaneConstraintsForPoints on empty index must throw std::invalid_argument");

  const LasPlaneIndex index = BuildLasPlaneIndex(scene, 0);
  Require(bool(index), "BuildLasPlaneIndex(workers=0) must clamp to >=1 worker and succeed");

  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  expect_invalid_arg([&] { (void)LasPlaneConstraintsForPoints(index, model, {0}, -0.10); },
                     "Negative max_distance must throw std::invalid_argument");
  expect_invalid_arg([&] { (void)LasPlaneConstraintsForPoints(index, model, {0}, 0.0); },
                     "Zero max_distance must throw std::invalid_argument");
  expect_invalid_arg([&] { (void)LasPlaneConstraintsForPoints(index, model, {0}, nan_val); },
                     "NaN max_distance must throw std::invalid_argument");
  expect_invalid_arg([&] { (void)LasPlaneConstraints(index, model, 0.30, -1.0); },
                     "Negative max_error must throw std::invalid_argument");
  expect_invalid_arg([&] { (void)LasPlaneConstraints(index, model, 0.30, nan_val); },
                     "NaN max_error must throw std::invalid_argument");
  expect_out_of_range([&] { (void)LasPlaneConstraintsForPoints(index, model, {999}, 0.30); },
                      "Out-of-range point id must throw std::out_of_range");

  const auto from_index_30 = LasPlaneConstraints(index, model, 0.30, 3.0);
  const auto single_shot_30 = LasPlaneConstraints(scene, model, 2, {}, 0.30, 3.0);
  Require(from_index_30.size() == 2 && single_shot_30.size() == from_index_30.size(),
          "0.30 m query must match points 0 and 1 and skip nonfinite point 4");
  for (size_t i = 0; i < from_index_30.size(); ++i) {
    Require(from_index_30[i].point == single_shot_30[i].point &&
                from_index_30[i].center == single_shot_30[i].center &&
                from_index_30[i].normal == single_shot_30[i].normal &&
                from_index_30[i].sigma == single_shot_30[i].sigma,
            "Reusable LasPlaneIndex must match single-shot LasPlaneConstraints bit-for-bit");
  }

  const auto from_index_10 = LasPlaneConstraints(index, model, ShutterPlaneMaxDistance, 3.0);
  Require(from_index_10.size() == 1 && from_index_10[0].point == 0,
          "0.10 m shutter radius must keep 4 cm point 0 and exclude 16 cm point 1");

  const auto scoped = LasPlaneConstraintsForPoints(index, model, {0, 1, 3, 4}, 0.30);
  Require(scoped.size() == 2 && scoped[0].point == 0 && scoped[1].point == 1 &&
              scoped[0].center == from_index_30[0].center &&
              scoped[1].center == from_index_30[1].center,
          "LasPlaneConstraintsForPoints must skip 2-view and nonfinite points while matching full query");
}

void TestShutterPolishPlaneHysteresisAndMergeGate() {
  TempDirGuard tmp("polish_plane_hysteresis");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& p) {
    return std::array<int32_t, 3>{int32_t(std::llround(p.x() / scale.x())),
                                  int32_t(std::llround(p.y() / scale.y())),
                                  int32_t(std::llround(p.z() / scale.z()))};
  };
  std::vector<LasPoint> records;
  // Wall A: y = 0, x in [-1.5, 1.5], z in [0, 2.4] (normal along Y).
  for (int ix = -60; ix <= 60; ++ix) {
    for (int iz = 0; iz <= 96; ++iz) {
      LasPoint p{};
      p.raw = to_raw({0.025 * ix, 0.0, 0.025 * iz});
      p.classification = 2;
      records.push_back(p);
    }
  }
  // Wall B: x = 1.9, y in [0.4, 2.4], z in [0, 2.4] (normal along X).
  for (int iy = 16; iy <= 96; ++iy) {
    for (int iz = 0; iz <= 96; ++iz) {
      LasPoint p{};
      p.raw = to_raw({1.9, 0.025 * iy, 0.025 * iz});
      p.classification = 2;
      records.push_back(p);
    }
  }
  const fs::path las_path = tmp.path / "two_walls.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const fs::path nav_path = tmp.path / "pos.txt";
  const fs::path enh_path = tmp.path / "enh.txt";
  {
    std::ofstream fn(nav_path), fe(enh_path);
    fn << std::fixed << std::setprecision(6);
    fe << std::fixed << std::setprecision(6);
    const std::array<Eigen::Vector3d, 4> pts{{Eigen::Vector3d(0.0, 0.0, 0.0),
                                              Eigen::Vector3d(10.0, 0.0, 0.0),
                                              Eigen::Vector3d(10.0, 10.0, 0.0),
                                              Eigen::Vector3d(0.0, 10.0, 5.0)}};
    for (size_t i = 0; i < pts.size(); ++i) {
      fn << "2400 " << (100.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' ' << (pts[i].y() + 1e3)
         << ' ' << (pts[i].z() + 1e3) << '\n';
      fe << "2400 " << (100.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
         << pts[i].z() << '\n';
    }
  }
  Scene scene;
  scene.las = las_path;
  scene.navigation = nav_path;
  scene.enh = enh_path;
  scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  const LasPlaneIndex index = BuildLasPlaneIndex(scene, 2);

  Reconstruction model;
  model.cameras = scene.cameras;
  model.images.resize(12);
  for (uint32_t i = 0; i < 12; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
  }
  auto add_pt = [&](const Eigen::Vector3d& xyz, double err, size_t views = 3) {
    ModelPoint pt;
    pt.xyz = xyz;
    pt.error = err;
    for (size_t v = 0; v < views; ++v)
      pt.track.push_back({uint32_t(v), 0});
    model.points.push_back(std::move(pt));
  };
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  add_pt({0.0, 0.04, 1.2}, 3.0, 3);      // 0: exact enter boundary (3.0 px)
  add_pt({0.4, 0.04, 1.2}, 3.2, 3);      // 1: above enter threshold in round 0
  add_pt({0.8, 0.04, 1.2}, 1.5, 4);      // 2: enters with 4 views, grows to 7 then 12 views
  add_pt({-0.4, 0.04, 1.2}, 1.0, 3);     // 3: active in round 0, temporarily leaves eligible_tracks
  add_pt({-0.8, 0.04, 1.2}, nan_val, 3); // 4: NaN error must not enter

  const std::set<uint64_t> all_five{0, 1, 2, 3, 4};
  PolishPlaneState state;

  // Input validation on empty index, invalid max_distance, and invalid hysteresis thresholds.
  auto expect_invalid_arg = [](auto&& fn, const std::string& msg) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Require(threw, msg);
  };
  LasPlaneIndex empty_index;
  expect_invalid_arg(
      [&] { (void)UpdatePolishPlanes(empty_index, model, {}, ShutterPlaneMaxDistance, state); },
      "UpdatePolishPlanes must throw on empty index even with empty eligible_tracks");
  expect_invalid_arg([&] { (void)UpdatePolishPlanes(index, model, {}, 0.0, state); },
                     "UpdatePolishPlanes must reject non-positive max_distance");
  expect_invalid_arg([&] { (void)UpdatePolishPlanes(index, model, {}, 0.10, state, 4.0, 3.0); },
                     "UpdatePolishPlanes must reject exit_error_px < enter_error_px");
  expect_invalid_arg([&] { (void)UpdatePolishPlanes(index, model, {}, 0.10, state, 3.0, nan_val); },
                     "UpdatePolishPlanes must reject NaN hysteresis thresholds");

  // Round 0: points 0, 2, 3 enter on Wall A; point 1 (> 3.0 px) and point 4 (NaN) excluded.
  const auto r0 = UpdatePolishPlanes(index, model, all_five, ShutterPlaneMaxDistance, state);
  Require(r0.size() == 3 && r0[0].point == 0 && r0[1].point == 2 && r0[2].point == 3,
          "Round 0 must activate points 0, 2, and 3 only");
  Require(std::abs(r0[0].normal.y()) > 0.98 && std::abs(r0[1].normal.y()) > 0.98 &&
              std::abs(r0[2].normal.y()) > 0.98,
          "Round 0 planes must bind to Wall A (normal along Y)");
  const PlaneConstraint pt0_r0 = r0[0];
  const PlaneConstraint pt2_r0 = r0[1];

  // Round 1:
  // - Point 0 hits exact exit boundary (4.5 px <= 4.5 px) AND moves next to Wall B:
  //   must remain active with its frozen Wall A plane (no churn, no wall switch).
  // - Point 1 error drops to 2.1 px: newly enters on Wall A.
  // - Point 2 track grows from 4 to 7 views: validates non-unit base_noise_sigma round-trip.
  // - Point 3 temporarily disappears from eligible_tracks (e.g. momentary non-positive depth):
  //   must be removed AND recorded in state.dropped.
  model.points[0].error = 4.5;
  model.points[0].xyz = {1.86, 1.2, 1.2};
  model.points[1].error = 2.1;
  model.points[2].track.clear();
  for (uint32_t v = 0; v < 7; ++v)
    model.points[2].track.push_back({v, 0});
  const std::set<uint64_t> without_three{0, 1, 2, 4};
  const auto r1 = UpdatePolishPlanes(index, model, without_three, ShutterPlaneMaxDistance, state);
  Require(r1.size() == 3 && r1[0].point == 0 && r1[1].point == 1 && r1[2].point == 2,
          "Round 1 must retain point 0, add point 1, keep point 2, and drop point 3");
  Require(state.dropped.count(3) == 1,
          "Active point leaving eligible_tracks must be marked dropped to prevent re-entry");
  Require(r1[0].center == pt0_r0.center && r1[0].normal == pt0_r0.normal &&
              r1[0].sigma == pt0_r0.sigma,
          "Active point at exact 4.5 px boundary must keep frozen plane without switching walls");
  Require(std::abs(r1[1].normal.y()) > 0.98, "Newly entered point 1 must bind to Wall A");
  Require(r1[2].center == pt2_r0.center && r1[2].normal == pt2_r0.normal &&
              std::abs(r1[2].sigma - pt2_r0.sigma * std::sqrt(4.0 / 7.0)) < 1e-12,
          "Growing 4->7 track length must rescale active sigma via PlaneTrackBoost round-trip");

  // Round 2:
  // - Point 0 exceeds exit threshold (4.8 > 4.5) -> dropped.
  // - Point 1 gets NaN error -> dropped.
  // - Point 2 grows to 12 views -> track_boost caps at 9 views (sqrt(4/9) relative to 4 views).
  // - Point 3 returns to eligible_tracks with error 1.0 px -> MUST remain dropped (monotonic).
  model.points[0].error = 4.8;
  model.points[1].error = nan_val;
  model.points[2].track.clear();
  for (uint32_t v = 0; v < 12; ++v)
    model.points[2].track.push_back({v, 0});
  const auto r2 = UpdatePolishPlanes(index, model, all_five, ShutterPlaneMaxDistance, state);
  Require(r2.size() == 1 && r2[0].point == 2 && state.dropped.count(0) == 1 &&
              state.dropped.count(1) == 1 && state.dropped.count(3) == 1,
          "Round 2 must drop points 0 (>4.5 px) and 1 (NaN), and keep point 3 dropped");
  Require(std::abs(r2[0].sigma - pt2_r0.sigma * std::sqrt(4.0 / 9.0)) < 1e-12,
          "12-view track must cap PlaneTrackBoost at 9 views");

  // Round 3: point 0 returns to Wall A with error 1.2 px, but remains monotonically dropped.
  model.points[0].error = 1.2;
  model.points[0].xyz = {0.0, 0.04, 1.2};
  const auto r3 = UpdatePolishPlanes(index, model, all_five, ShutterPlaneMaxDistance, state);
  Require(r3.size() == 1 && r3[0].point == 2,
          "Dropped point must not re-enter in subsequent polish rounds");

  // Merge gate scales with scene track count while honoring plane_improved override.
  Require(PolishMinExtraMerges(10000) == 200, "Small-scene merge floor must be 200");
  Require(PolishMinExtraMerges(164000) == 410, "164k-track merge threshold must be 410");
  Require(PolishMinExtraMerges(213000) == 532, "213k-track merge threshold must be 532");
  Require(PolishMinExtraMerges(305000) == 762, "305k-track merge threshold must be 762");
  Require(!ShouldRunExtraPolishRound(156, 213000, false),
          "0.07% merge tail without plane improvement must not trigger extra polish BA");
  Require(!ShouldRunExtraPolishRound(224, 305000, false),
          "0.07% merge tail on large scene must not trigger extra polish BA");
  Require(ShouldRunExtraPolishRound(422, 164000, false),
          ">=0.25% merge wave must still trigger extra polish BA");
  Require(!ShouldRunExtraPolishRound(84, 164000, false),
          "0.05% merge tail must stop polish loop");
  Require(ShouldRunExtraPolishRound(0, 305000, true),
          "Significant plane_p90 improvement must override merge threshold");

  Require(PolishPlaneFitImproved(0.045, 0.041),
          "Same-set >3 mm p90 drop above 2 cm must report plane improvement");
  Require(!PolishPlaneFitImproved(0.045, 0.042),
          "<=3 mm p90 drop must not trigger extra polish round");
  Require(!PolishPlaneFitImproved(0.025, 0.020),
          "Exact 2 cm plane fit must not trigger extra polish round");
  Require(!PolishPlaneFitImproved(std::numeric_limits<double>::infinity(), 0.03),
          "Nonfinite plane p90 must not report improvement");
}

void TestOptimizationGlobalNavResistsOpenChainBow() {
  // Long open chain (40 frames, local-only visibility across 4 adjacent frames — modeling a dense
  // forest path with no long-range sightlines) subjected to a small systematic rolling-shutter-like
  // pixel bias (+0.6 px horizontal shift per frame proportional to depth/row). Global nav anchor
  // must resist low-frequency bow (< 5 cm max drift) without breaking bent-SLAM redescending.
  const Camera cam = MakeFisheyeCamera(0);
  Scene scene;
  scene.cameras = {cam, cam};
  Reconstruction model;
  model.cameras = scene.cameras;

  const uint32_t n_images = 40;
  scene.images.resize(n_images);
  model.images.resize(n_images);
  std::vector<Eigen::Vector3d> c_true(n_images), nav(n_images);
  for (uint32_t i = 0; i < n_images; ++i) {
    scene.images[i].id = i;
    scene.images[i].camera = 0;
    scene.images[i].week = 2400;
    scene.images[i].seconds = 100.0 + double(i);
    scene.images[i].name = "L/bow_" + std::to_string(i) + "-L.JPG";
    c_true[i] = Eigen::Vector3d(double(i) * 0.7, 0.0, 0.0);
    nav[i] = c_true[i];
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c_true[i]);
  }
  // Create dense short-span tracks (seen only by 4 consecutive frames each) with mild asymmetric
  // rolling-shutter-like x-pixel shear that induces a systematic curvature pull in global-shutter BA.
  for (uint32_t i = 0; i + 3 < n_images; ++i) {
    for (int iy = -3; iy <= 3; ++iy) {
      for (int id = 0; id < 2; ++id) {
        const double z = 3.0 + 1.5 * double(id);
        const Eigen::Vector3d pt_true((double(i) + 1.5) * 0.7, double(iy) * 0.45, z);
        ModelPoint pt;
        pt.xyz = pt_true;
        for (uint32_t k = 0; k < 4; ++k) {
          const uint32_t img = i + k;
          const Eigen::Vector3d v = pt_true - c_true[img];
          Eigen::Vector2d px = cam.Project(v);
          // Shear proportional to image row (top vs bottom readout lag) + slight forward shift.
          const double s = (px.y() - 0.5 * double(cam.height)) / double(cam.height);
          px.x() += 4.0 * s + 0.15 * double(k) * double(k);
          if (px.x() < 0.0 || px.x() >= cam.width || px.y() < 0.0 || px.y() >= cam.height)
            continue;
          const uint32_t f = uint32_t(model.images[img].pixels.size());
          model.images[img].pixels.push_back(px);
          model.images[img].points.push_back(NoPoint);
          pt.track.push_back({img, f});
        }
        if (pt.track.size() >= 3)
          model.points.push_back(std::move(pt));
      }
    }
  }
  model.RebuildReferences();

  const auto rel_pos = BuildRelativePositionPriors(scene, model, nav);
  OptimizationOptions ba_opt;
  ba_opt.workers = 2;
  ba_opt.iterations = 100;
  ba_opt.navigation = nav;
  ba_opt.relative_positions = rel_pos;
  Optimize(model, scene.cameras, "fixed", ba_opt);

  double max_err = 0.0;
  for (uint32_t i = 0; i < n_images; ++i)
    max_err = std::max(max_err, (model.images[i].pose.Center() - nav[i]).norm());
  Require(max_err < 0.06,
          "Open-chain trajectory under rolling-shutter bias must not bow > 6 cm off nav, got " +
              std::to_string(max_err) + " m");
}

void TestAlignmentBentSlamDriftUpToFiveMeters() {
  // Verify FilterSparseStructure retains coherently bent-SLAM wall points when drift is 2.6 m
  // (> old 2.0 m cap, <= 5.0 m MaxBentSlamDriftM) while still pruning floating outliers.
  TempDirGuard tmp("bent_slam_drift_5m");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& p) {
    return std::array<int32_t, 3>{int32_t(std::llround(p.x() / scale.x())),
                                  int32_t(std::llround(p.y() / scale.y())),
                                  int32_t(std::llround(p.z() / scale.z()))};
  };

  std::vector<LasPoint> records;
  for (int ix = -90; ix <= 90; ++ix) {
    for (int iy = -70; iy <= 70; ++iy) {
      LasPoint p{};
      p.raw = to_raw({0.05 * ix, 0.05 * iy, 4.0});
      p.classification = 2;
      records.push_back(p);
    }
  }
  const fs::path las_path = tmp.path / "bent_wall_2p6m.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const fs::path nav_path = tmp.path / "pos.txt";
  const fs::path enh_path = tmp.path / "enh.txt";
  {
    std::ofstream fn(nav_path), fe(enh_path);
    fn << std::fixed << std::setprecision(6);
    fe << std::fixed << std::setprecision(6);
    const std::array<Eigen::Vector3d, 4> pts{{Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(10, 0, 0),
                                              Eigen::Vector3d(10, 10, 0),
                                              Eigen::Vector3d(0, 10, 5)}};
    for (size_t i = 0; i < pts.size(); ++i) {
      fn << "2400 " << (300.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' '
         << (pts[i].y() + 1e3) << ' ' << (pts[i].z() + 1e3) << '\n';
      fe << "2400 " << (300.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
         << pts[i].z() << '\n';
    }
  }

  const Camera cam0 = MakeFisheyeCamera(0);
  const Camera cam1 = MakeFisheyeCamera(1);
  Scene scene;
  scene.las = las_path;
  scene.navigation = nav_path;
  scene.enh = enh_path;
  scene.cameras = {cam0, cam1};
  Reconstruction model;
  model.cameras = scene.cameras;

  const uint32_t n_close = 10;
  const uint32_t n_far = 4;
  const uint32_t n_imgs = n_close + n_far;
  const Eigen::Vector3d coherent_drift(0.0, 0.0, 2.60);
  const Eigen::Vector3d far_pass_drift(0.0, 0.0, 0.40);
  scene.images.resize(n_imgs);
  model.images.resize(n_imgs);
  for (uint32_t i = 0; i < n_close; ++i) {
    const Eigen::Vector3d nav_c(-2.25 + 0.50 * double(i), (i % 2 == 0) ? -0.35 : 0.35, 0.0);
    const Eigen::Vector3d sfm_c = nav_c + coherent_drift;
    scene.images[i].id = i;
    scene.images[i].camera = i % 2;
    scene.images[i].week = 2400;
    scene.images[i].seconds = 300.0 + double(i) * 0.5;
    scene.images[i].name = (i % 2 == 0 ? "L/w_" : "R/w_") + std::to_string(i) + ".JPG";
    scene.images[i].navigation_raw = nav_c + Eigen::Vector3d(1e3, 1e3, 1e3);
    model.images[i].camera = i % 2;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -sfm_c);
  }
  // Farther earlier-pass cameras seeing the same wall from further back (z = 1.6 m with 0.4 m
  // drift -> 4.6 m range vs 4.0 m for the close pass) with 2.2 m different SLAM drift.
  for (uint32_t j = 0; j < n_far; ++j) {
    const uint32_t i = n_close + j;
    const Eigen::Vector3d nav_c(-1.5 + double(j), 0.0, 1.6);
    const Eigen::Vector3d sfm_c = nav_c + far_pass_drift;
    scene.images[i].id = i;
    scene.images[i].camera = i % 2;
    scene.images[i].week = 2400;
    scene.images[i].seconds = 100.0 + double(j) * 0.5;
    scene.images[i].name = (i % 2 == 0 ? "L/far_" : "R/far_") + std::to_string(j) + ".JPG";
    scene.images[i].navigation_raw = nav_c + Eigen::Vector3d(1e3, 1e3, 1e3);
    model.images[i].camera = i % 2;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -sfm_c);
  }

  // Also add an isolated zero-drift camera placed 10 cm closer to the wall than the 2.6 m pass
  // to verify LasSupportDistances::track_drift skips an isolated closest anchor and falls back
  // cleanly to the next closest >= 2-view coherent 2.6 m cluster.
  {
    const uint32_t iso_id = uint32_t(model.images.size());
    Exposure exp;
    exp.id = iso_id;
    exp.camera = 0;
    exp.frame = int(iso_id);
    exp.week = 2400;
    exp.seconds = 500.0;
    exp.pose_seconds = exp.seconds;
    exp.name = "L/iso.JPG";
    const Eigen::Vector3d iso_c(0.0, 0.0, 2.75);
    exp.navigation_raw = iso_c;  // zero drift (vs 2.60 m on main pass), yet closer to z = 6.60 wall
    scene.images.push_back(exp);
    ModelImage im;
    im.camera = 0;
    im.registered = true;
    im.pose.Set(Eigen::Quaterniond::Identity(), -iso_c);
    model.images.push_back(im);
  }
  const uint32_t n_imgs_all = uint32_t(model.images.size());
  auto add_observed_point = [&](const Eigen::Vector3d& xyz, bool include_iso = false) {
    ModelPoint pt;
    pt.xyz = xyz;
    for (uint32_t i = 0; i < (include_iso ? n_imgs_all : n_imgs); ++i) {
      const auto& c = model.cameras[model.images[i].camera];
      const Eigen::Vector3d v = model.images[i].pose.Apply(xyz);
      if (v.z() <= 0.5)
        continue;
      const Eigen::Vector2d px = c.Project(v);
      if (px.x() < 0.0 || px.x() >= c.width || px.y() < 0.0 || px.y() >= c.height)
        continue;
      const uint32_t f = uint32_t(model.images[i].pixels.size());
      model.images[i].pixels.push_back(px);
      model.images[i].points.push_back(NoPoint);
      pt.track.push_back({i, f});
    }
    pt.error = 0.0;
    model.points.push_back(std::move(pt));
  };

  // Wall shifted by +2.60 m along Z (z = 6.60 m vs raw LAS z = 4.00 m); all wall points also
  // observed by the closer isolated zero-drift camera to verify multi-anchor cluster fallback.
  for (int ix = -4; ix <= 5; ++ix)
    for (int iy = -4; iy <= 3; ++iy)
      add_observed_point({double(ix) * 0.75, double(iy) * 0.65, 6.60}, true);
  const size_t n_wall = model.points.size();
  // Floating outliers far from both raw LAS (4.0 m) and drifted wall (6.6 m).
  for (int k = 0; k < 12; ++k)
    add_observed_point({-1.5 + 0.5 * double(k % 6), (k < 6) ? -0.8 : 0.8, 5.20});
  model.RebuildReferences();

  AlignmentLimits limits;
  limits.median_m = 0.10;
  limits.p90_m = 0.20;
  const Json rep = FilterSparseStructure(scene, model, limits);

  size_t kept_wall = 0, kept_floaters = 0;
  for (size_t id = 0; id < model.points.size(); ++id) {
    if (model.points[id].track.empty())
      continue;
    if (id < n_wall)
      ++kept_wall;
    else
      ++kept_floaters;
  }
  Require(kept_wall >= n_wall - 2,
          "2.6 m coherent bent-SLAM wall must be retained by cleanup, kept " +
              std::to_string(kept_wall) + "/" + std::to_string(n_wall));
  Require(kept_floaters == 0,
          "Floating outliers must still be removed, kept " + std::to_string(kept_floaters));
  Require(rep.at("removed_images").empty(),
          "No cameras should be dropped on a coherent 2.6 m bent-SLAM segment: " +
              rep.at("removed_images").dump());

  // Part 2: ComputeCoherentImageDrift verifies temporal/spatial coherence up to 5.0 m while
  // rejecting isolated misplaced poses and > 5.0 m wild drift.
  {
    Scene cscene;
    Reconstruction cmodel;
    cscene.cameras = {cam0, cam1};
    cmodel.cameras = cscene.cameras;
    const uint32_t n = 14;
    cscene.images.resize(n);
    cmodel.images.resize(n);
    std::vector<Eigen::Vector3d> cnav(n);
    const Eigen::Vector3d pass2_drift(0.0, 0.0, 2.60);
    // Pass 1 (images 0..5, t=100..105 s): zero drift along x=0..5 m.
    // Pass 2 (images 6..11, t=500..505 s): same x=0..5 m spatial corridor with coherent +2.60 m drift.
    // Image 12 (t=106 s): rogue misplaced outlier shifted +2.60 m while pass-1 neighbors have 0 m drift.
    // Image 13 (t=506 s): coherent pass-2 frame shifted +5.50 m (> 5.0 m cap).
    for (uint32_t i = 0; i < 6; ++i) {
      cscene.images[i].id = i;
      cscene.images[i].week = 2400;
      cscene.images[i].seconds = 100.0 + double(i);
      cnav[i] = Eigen::Vector3d(double(i), 0.0, 0.0);
      cmodel.images[i].registered = true;
      cmodel.images[i].pose.Set(Eigen::Quaterniond::Identity(), -cnav[i]);
    }
    for (uint32_t i = 0; i < 6; ++i) {
      const uint32_t id = 6 + i;
      cscene.images[id].id = id;
      cscene.images[id].week = 2400;
      cscene.images[id].seconds = 500.0 + double(i);
      cnav[id] = Eigen::Vector3d(double(i), 0.0, 0.0);
      cmodel.images[id].registered = true;
      cmodel.images[id].pose.Set(Eigen::Quaterniond::Identity(), -(cnav[id] + pass2_drift));
    }
    cscene.images[12].id = 12;
    cscene.images[12].week = 2400;
    cscene.images[12].seconds = 106.0;
    cnav[12] = Eigen::Vector3d(6.0, 0.0, 0.0);
    cmodel.images[12].registered = true;
    cmodel.images[12].pose.Set(Eigen::Quaterniond::Identity(), -(cnav[12] + pass2_drift));

    cscene.images[13].id = 13;
    cscene.images[13].week = 2400;
    cscene.images[13].seconds = 506.0;
    cnav[13] = Eigen::Vector3d(6.0, 0.0, 0.0);
    cmodel.images[13].registered = true;
    cmodel.images[13].pose.Set(Eigen::Quaterniond::Identity(),
                               -(cnav[13] + Eigen::Vector3d(0.0, 0.0, 5.50)));

    Eigen::Vector3d d;
    Require(!ComputeCoherentImageDrift(cscene, cmodel, cnav, 2, d),
            "Zero-drift pass-1 frame must not activate drift compensation");
    Require(ComputeCoherentImageDrift(cscene, cmodel, cnav, 8, d) &&
                (d - pass2_drift).norm() < 1e-9,
            "Coherent 2.6 m pass-2 bent-SLAM frame must activate compensation despite pass-1 loop overlap");
    Require(!ComputeCoherentImageDrift(cscene, cmodel, cnav, 12, d),
            "Isolated rogue misplaced image at 2.6 m drift must NOT be compensated");
    Require(!ComputeCoherentImageDrift(cscene, cmodel, cnav, 13, d),
            "Drift exceeding 5.0 m cap must NOT be compensated");

    // Spatial fallback branch (has_distinct_time == false): all images share one timestamp.
    Scene spatial_scene = cscene;
    for (auto& im : spatial_scene.images)
      im.seconds = 100.0;
    // Spatial corridor around x=10..15 m with coherent +2.60 m drift on images 6..11.
    std::vector<Eigen::Vector3d> snav = cnav;
    Reconstruction smodel = cmodel;
    for (uint32_t i = 0; i < 6; ++i) {
      const uint32_t id = 6 + i;
      snav[id] = Eigen::Vector3d(20.0 + double(i), 0.0, 0.0);
      smodel.images[id].pose.Set(Eigen::Quaterniond::Identity(), -(snav[id] + pass2_drift));
    }
    Require(ComputeCoherentImageDrift(spatial_scene, smodel, snav, 8, d) &&
                (d - pass2_drift).norm() < 1e-9,
            "Spatial-neighbor fallback must accept coherent 2.6 m bent-SLAM drift");
    Require(!ComputeCoherentImageDrift(spatial_scene, smodel, snav, 12, d),
            "Spatial-neighbor fallback must still reject isolated rogue outlier");
  }
}

void TestShutterPerImageValidationSceneFloor() {
  // Hyper-sharp frame (0.45 -> 0.72 px) on an improved scene (1.28 -> 1.04 px) remains well below
  // scene median and must pass per-image validation.
  const double sharp_limit = PerImageValidationLimit(0.450, 0.073, 1.277, 1.038);
  Require(std::abs(sharp_limit - 1.038) < 1e-9 && 0.723 <= sharp_limit,
          "Hyper-sharp frame remaining below improved scene median must pass validation");
  // Real per-image degradation above scene median must still be caught by the per-image rule.
  const double real_deg_limit = PerImageValidationLimit(1.213, 0.166, 1.325, 1.052);
  Require(real_deg_limit < 1.613,
          "Genuine degradation above scene median must still fail per-image validation");
  // A bad axis that inflates scene_after above scene_before must not raise the floor above before.
  const double bad_axis_limit = PerImageValidationLimit(0.450, 0.073, 1.100, 1.900);
  Require(std::abs(bad_axis_limit - 1.100) < 1e-9,
          "Degraded candidate axis must not loosen floor beyond scene_before median");
  // Non-finite scene medians must safely fall back to the pure per-image limit.
  const double nan_limit = PerImageValidationLimit(0.450, 0.073, NAN, 1.038);
  Require(std::abs(nan_limit - (0.450 * 1.1 + 0.1 + 0.073)) < 1e-9,
          "Non-finite scene median must fall back to per-image limit");

  // Pose-transported validation point seeding: when BA shifts a near-field stationary camera block
  // by 0.35 m along +Z onto a LAS surface, a stale 0.30 m pre-BA point falls behind the new camera
  // (z = -0.05 m), where bare RefineShutterPoint would abort with INFINITY; SeedPointForUpdatedPoses
  // must transport it cleanly into the updated frame so RefineShutterPoint converges to < 0.01 px.
  {
    Camera cam = MakeFisheyeCamera(0);
    Reconstruction model;
    model.cameras = {cam, cam};
    model.images.resize(3);
    std::vector<Pose> old_poses(3);
    const Eigen::Vector3d old_pt(0.05, -0.03, 0.30);
    const Eigen::Vector3d shift(0.0, 0.0, 0.35);
    const Eigen::Vector3d new_pt = old_pt + shift;
    ShutterMotion motion;
    motion.axis = 1;
    motion.readout = {0.03, 0.03};
    motion.rotation.assign(3, Eigen::Vector3d::Zero());
    motion.velocity.assign(3, Eigen::Vector3d::Zero());
    std::vector<Observation> track;
    for (uint32_t i = 0; i < 3; ++i) {
      const Eigen::Vector3d c_old(0.04 * double(i), 0.0, 0.0);
      old_poses[i].Set(Eigen::Quaterniond::Identity(), -c_old);
      model.images[i].camera = 0;
      model.images[i].registered = true;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -(c_old + shift));
      model.images[i].pixels = {cam.Project(model.images[i].pose.Apply(new_pt))};
      model.images[i].points = {0};
      track.push_back({i, 0});
    }
    Require(!std::isfinite(ShutterError(model, motion, track[0], old_pt)),
            "Stale pre-BA point must be behind shifted camera to exercise the bug");
    Eigen::Vector3d seeded = SeedPointForUpdatedPoses(old_poses, model, motion, track, old_pt);
    RefineShutterPoint(model, motion, track, seeded);
    Require((seeded - new_pt).norm() < 1e-4, "Seeded validation point must match shifted truth");
    for (const auto& o : track)
      Require(ShutterError(model, motion, o, seeded) < 0.01,
              "Seeded near-field validation error must stay < 0.01 px");
  }
}

void TestSfmMinMetricRangeRejectsZeroBaselineNearPoints() {
  Reconstruction model;
  model.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  model.images.resize(4);
  for (uint32_t i = 0; i < 4; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
  }
  // Views 0 & 1: 0.3 mm baseline; view 2: 20 cm baseline; view 3: grazing 5 cm away from ground_pt.
  model.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.0, 0.0, 0.0));
  model.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.0003, 0.0, 0.0));
  model.images[2].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.20, 0.0, 0.0));
  model.images[3].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.10, 0.0, -0.29));

  const Eigen::Vector3d phantom_pt(0.00015, 0.0, 0.012);  // 1.2 cm inside-the-lens artifact
  const Eigen::Vector3d ground_pt(0.10, 0.0, 0.34);       // 34 cm real ground (5 cm from view 3)
  for (uint32_t i : {0u, 1u}) {
    model.images[i].pixels.push_back(
        model.cameras[0].Project(model.images[i].pose.Apply(phantom_pt)));
    model.images[i].points.push_back(NoPoint);
  }
  for (uint32_t i : {0u, 2u, 3u}) {
    model.images[i].pixels.push_back(
        model.cameras[0].Project(model.images[i].pose.Apply(ground_pt)));
    model.images[i].points.push_back(NoPoint);
  }
  // Extra valid view 1 observation of ground_pt (at 34 cm) for testing AddPoint update branch.
  model.images[1].pixels.push_back(
      model.cameras[0].Project(model.images[1].pose.Apply(ground_pt)));
  model.images[1].points.push_back(NoPoint);

  uint64_t id_phantom = NoPoint;
  const std::vector<Observation> obs_phantom = {{0, 0}, {1, 0}};
  Require(!AddPoint(model, obs_phantom, id_phantom, false, MinMetricRangeM),
          "Metric AddPoint must reject 1.2 cm zero-baseline inside-the-lens phantom point");

  // New-point branch with one grazing <10 cm camera (view 3) must pre-filter view 3 and still keep
  // the valid 34 cm point from views 0 and 2.
  uint64_t id_ground = NoPoint;
  const std::vector<Observation> obs_ground_with_grazing = {{0, 1}, {2, 0}, {3, 0}};
  Require(AddPoint(model, obs_ground_with_grazing, id_ground, false, MinMetricRangeM) &&
              id_ground != NoPoint && model.points[id_ground].track.size() == 2,
          "Metric AddPoint must exclude grazing <10 cm camera without rejecting valid 34 cm point");

  // Update branch (identity != NoPoint) with both valid view 1 and grazing view 3 must append
  // view 1 and skip grazing view 3 without rolling back the update.
  const std::vector<Observation> obs_ground_update = {{0, 1}, {1, 1}, {2, 0}, {3, 0}};
  Require(AddPoint(model, obs_ground_update, id_ground, false, MinMetricRangeM) &&
              model.points[id_ground].track.size() == 3,
          "Metric AddPoint update branch must attach valid view 1 and skip grazing view 3");

  // Verify Reconstruction::FilterSubset and ShutterMotion Filter prune <min_range points cleanly.
  uint64_t id_pre = NoPoint;
  Require(AddPoint(model, obs_phantom, id_pre, false, 0.0) && id_pre != NoPoint,
          "Dimensionless AddPoint (min_range=0) should still triangulate pre-metric point");
  model.FilterSubset({0u, 1u}, 6., .5, MinMetricRangeM);
  Require(model.points[id_pre].track.empty() && !model.points[id_ground].track.empty(),
          "Metric FilterSubset must prune <MinMetricRangeM phantom point while keeping 34 cm ground");

  uint64_t id_pre2 = NoPoint;
  Require(AddPoint(model, obs_phantom, id_pre2, false, 0.0) && id_pre2 != NoPoint,
          "Pre-metric triangulation failed for shutter Filter check");
  ShutterMotion zero_motion;
  zero_motion.axis = 1;
  zero_motion.readout = {0.0, 0.0};
  zero_motion.rotation.assign(4, Eigen::Vector3d::Zero());
  zero_motion.velocity.assign(4, Eigen::Vector3d::Zero());
  model.Filter(6., .5, 1, &zero_motion, MinShutterRangeM);
  Require(model.points[id_pre2].track.empty() && !model.points[id_ground].track.empty(),
          "Shutter Filter must prune <MinShutterRangeM phantom point while keeping 34 cm ground");
}

void TestShutterReanchorRigOutliersBentSlamAndCoherentBlock() {
  const Eigen::Quaterniond q_ext(
      Eigen::AngleAxisd(-0.6, Eigen::Vector3d(0.0, 1.0, 0.0)));
  const Eigen::Vector3d t_ext(-0.035, 0.002, -0.078);
  Pose gt_rig;
  gt_rig.Set(q_ext, t_ext);

  auto make_fixture = [&](size_t n_frames, const std::vector<double>& times,
                          const std::vector<Eigen::Vector3d>& drifts) {
    Scene scene;
    scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
    Reconstruction model;
    model.cameras = scene.cameras;
    ShutterInputs inputs;
    for (size_t f = 0; f < n_frames; ++f) {
      const uint32_t l = uint32_t(2 * f), r = uint32_t(2 * f + 1);
      const Eigen::Vector3d p_l(double(f) * 0.6, 0.0, 0.0);
      const Eigen::Quaterniond q_l = Eigen::Quaterniond::Identity();
      const RigFrame rf{l, r, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()};
      Pose pose_l;
      pose_l.Set(q_l, -(q_l * (p_l + drifts[f])));
      const Pose pose_r = PredictCompanionPose(pose_l, gt_rig, rf, true);
      for (uint32_t cid = 0; cid < 2; ++cid) {
        Exposure exp;
        exp.id = uint32_t(scene.images.size());
        exp.camera = cid;
        exp.frame = int(f);
        exp.week = 2400;
        exp.seconds = times[f];
        exp.pose_seconds = exp.seconds;
        scene.images.push_back(exp);

        ModelImage im;
        im.camera = cid;
        im.registered = true;
        im.pose = cid == 0 ? pose_l : pose_r;
        model.images.push_back(im);
        inputs.navigation.push_back((cid == 0 ? pose_l.Center() : pose_r.Center()) - drifts[f]);
      }
      inputs.frames.push_back(rf);
    }
    return std::tuple{scene, model, inputs};
  };

  // Case A: Isolated 6 cm outlier & 3 deg rotation outlier inside 2.6 m bent SLAM must be snapped
  //         back accurately; coherent 6-frame stationary block (6.0 cm L-R offset, outside
  //         RigExtrinsic's 5 cm inlier mean) must NOT be zigzagged at interior or boundary frames.
  {
    const size_t nf = 20;
    std::vector<double> times(nf);
    std::vector<Eigen::Vector3d> drifts(nf, Eigen::Vector3d(-0.3, 2.55, -0.4));
    for (size_t f = 0; f < nf; ++f)
      times[f] = 100.0 + double(f) * 0.8;
    auto [scene, model, inputs] = make_fixture(nf, times, drifts);

    // Frame 4: isolated 6 cm jump on R inside 2.6 m bent SLAM.
    const uint32_t r4 = 2 * 4 + 1;
    const Eigen::Vector3d gt_r4_c = model.images[r4].pose.Center();
    model.images[r4].pose.Set(model.images[r4].pose.Rotation(),
                              -(model.images[r4].pose.Rotation() *
                                (gt_r4_c + Eigen::Vector3d(0.06, 0.0, 0.0))));

    // Frames 12..17: coherent 6-frame stationary block with uniform 6.0 cm R offset.
    for (size_t f = 12; f <= 17; ++f) {
      const uint32_t rf_id = uint32_t(2 * f + 1);
      const Eigen::Vector3d shifted =
          model.images[rf_id].pose.Center() + Eigen::Vector3d(0.0, 0.06, 0.0);
      model.images[rf_id].pose.Set(model.images[rf_id].pose.Rotation(),
                                   -(model.images[rf_id].pose.Rotation() * shifted));
    }

    // Frame 8: large 3 deg rotation outlier on L.
    const uint32_t l8 = 2 * 8;
    const Eigen::Quaterniond gt_l8_q = model.images[l8].pose.Rotation();
    const Eigen::Vector3d gt_l8_c = model.images[l8].pose.Center();
    const Eigen::Quaterniond bad_q =
        (Eigen::AngleAxisd(3.0 * Pi / 180.0, Eigen::Vector3d::UnitZ()) * gt_l8_q).normalized();
    model.images[l8].pose.Set(bad_q, -(bad_q * gt_l8_c));

    const size_t moved = ReanchorRigOutliers(scene, model, inputs, 1);
    Require(moved == 2,
            "Expected exactly 2 reanchors (isolated r4 + rotation l8, 0 on coherent block), got " +
                std::to_string(moved));
    RequireNear(model.images[r4].pose.Center(), gt_r4_c, 1e-6,
                "Isolated 6 cm outlier in 2.6 m bent SLAM was not snapped back");
    RequireNearScalar(model.images[l8].pose.Rotation().angularDistance(gt_l8_q), 0.0, 1e-6,
                      "Large rotation outlier was not snapped back");
  }

  // Case B1 & B2: Single-sided missing temporal neighbors inside 2.6 m bent SLAM must NOT compare
  //               local cm deviation against 2.6 m global drift and flip the wrong lens.
  {
    const size_t nf = 14;
    std::vector<double> times(nf);
    std::vector<Eigen::Vector3d> drifts(nf, Eigen::Vector3d(0.0, 2.60, 0.0));
    for (size_t f = 0; f < nf; ++f)
      times[f] = 100.0 + double(f) * 0.8;

    // B1: 6-L (known, has neighbors) jumped +7 cm while 6-R (orphan) is healthy -> snap 6-L.
    {
      auto [scene, model, inputs] = make_fixture(nf, times, drifts);
      for (size_t f : {4u, 5u, 7u, 8u})
        model.images[2 * f + 1].registered = false;
      const uint32_t l6 = 2 * 6, r6 = 2 * 6 + 1;
      const Eigen::Vector3d gt_l6_c = model.images[l6].pose.Center();
      const Eigen::Vector3d gt_r6_c = model.images[r6].pose.Center();
      model.images[l6].pose.Set(model.images[l6].pose.Rotation(),
                                -(model.images[l6].pose.Rotation() *
                                  (gt_l6_c + Eigen::Vector3d(0.07, 0.0, 0.0))));
      const size_t moved = ReanchorRigOutliers(scene, model, inputs, 1);
      Require(moved == 1, "Single-sided orphan B1 must reanchor the 1 jumping known lens");
      RequireNear(model.images[l6].pose.Center(), gt_l6_c, 1e-6,
                  "B1: jumping known lens must be snapped to healthy orphan");
      RequireNear(model.images[r6].pose.Center(), gt_r6_c, 1e-9,
                  "B1: healthy orphan must NOT be corrupted by 2.6 m global drift fallback");
    }

    // B2: 6-L (known, has neighbors) is smooth while 6-R (orphan) jumped +7 cm -> snap 6-R.
    {
      auto [scene, model, inputs] = make_fixture(nf, times, drifts);
      for (size_t f : {4u, 5u, 7u, 8u})
        model.images[2 * f + 1].registered = false;
      const uint32_t l6 = 2 * 6, r6 = 2 * 6 + 1;
      const Eigen::Vector3d gt_l6_c = model.images[l6].pose.Center();
      const Eigen::Vector3d gt_r6_c = model.images[r6].pose.Center();
      model.images[r6].pose.Set(model.images[r6].pose.Rotation(),
                                -(model.images[r6].pose.Rotation() *
                                  (gt_r6_c + Eigen::Vector3d(0.07, 0.0, 0.0))));
      const size_t moved = ReanchorRigOutliers(scene, model, inputs, 1);
      Require(moved == 1, "Single-sided orphan B2 must reanchor the 1 jumping orphan lens");
      RequireNear(model.images[r6].pose.Center(), gt_r6_c, 1e-6,
                  "B2: jumping orphan lens must be snapped to smooth known lens");
      RequireNear(model.images[l6].pose.Center(), gt_l6_c, 1e-9,
                  "B2: smooth known lens must NOT be moved");
    }
  }

  // Case C: Coherent 4.5 cm block (inside RigExtrinsic's 5 cm inlier radius, causing mild rig
  //         mean pull) must still NOT snap its step-boundary frames because local_dev <= 2.5 cm.
  {
    const size_t nf = 20;
    std::vector<double> times(nf);
    std::vector<Eigen::Vector3d> drifts(nf, Eigen::Vector3d(0.1, -1.8, 0.2));
    for (size_t f = 0; f < nf; ++f)
      times[f] = 200.0 + double(f) * 0.8;
    auto [scene, model, inputs] = make_fixture(nf, times, drifts);
    for (size_t f = 12; f <= 17; ++f) {
      const uint32_t rf_id = uint32_t(2 * f + 1);
      const Eigen::Vector3d shifted =
          model.images[rf_id].pose.Center() + Eigen::Vector3d(0.0, 0.045, 0.0);
      model.images[rf_id].pose.Set(model.images[rf_id].pose.Rotation(),
                                   -(model.images[rf_id].pose.Rotation() * shifted));
    }
    const size_t moved = ReanchorRigOutliers(scene, model, inputs, 1);
    Require(moved == 0,
            "Coherent 4.5 cm block must not snap interior or boundary frames, got " +
                std::to_string(moved));
  }
}

void TestPhotometricBlindLasVerificationAndNormalFusion() {
  auto encode_oct = [](Eigen::Vector3f n) -> uint32_t {
    n.normalize();
    const float s = std::abs(n.x()) + std::abs(n.y()) + std::abs(n.z());
    float x = n.x() / s, y = n.y() / s;
    if (n.z() < 0.f) {
      const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
      const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
      x = fx;
      y = fy;
    }
    const uint32_t u = uint32_t(std::lround((x * 0.5f + 0.5f) * 65534.f)) + 1u;
    const uint32_t v = uint32_t(std::lround((y * 0.5f + 0.5f) * 65534.f)) + 1u;
    return (u << 16) | v;
  };
  auto decode_normal_rgb = [](const uint8_t* rgb) -> Eigen::Vector3d {
    return {double(rgb[2]) / 127.5 - 1.0, double(rgb[1]) / 127.5 - 1.0,
            double(rgb[0]) / 127.5 - 1.0};
  };

  Camera grid;
  grid.label = "L";
  grid.width = 96;
  grid.height = 96;
  grid.params = {120.0, 120.0, 48.0, 48.0, 0.0, 0.0, 0.0, 0.0};
  const MonocularLens lens = PlanMonocularLens(grid, grid, 64);
  Image allowed = Image::Create(96, 96, 1, PixelType::U8, false);
  std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

  MonocularEstimate est;
  est.normal = Image::Create(64, 64, 3, PixelType::F32, false);
  est.logd = Image::Create(64, 64, 1, PixelType::F32, true);
  est.sky = Image::Create(64, 64, 1, PixelType::F32, true);
  est.see_through = Image::Create(64, 64, 1, PixelType::F32, true);
  est.valid = Image::Create(64, 64, 1, PixelType::F32, false);
  est.log_scale = std::log(3.5f);  // Monocular predicts flat 3.5 m wall facing (0, 0, -1)
  est.transform = {64, 0, 0, 64, 64, false};
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x) {
      est.valid.At<float>(y, x) = 1.0f;
      float* np = &est.normal.At<float>(y, x, 0);
      np[0] = 0.0f;
      np[1] = 0.0f;
      np[2] = -1.0f;
    }

  // Construct grid RGB with 4 distinct photometric regimes:
  // - Background bright textured sunlit rock (120..150, d_las = 3.5 m) -> non-blind
  // - Patch 1 [10..30) x [10..30): underexposed dark tunnel with subtle blue sky haze (R=2, G=3, B=14)
  //   where active LiDAR sees true 15.0 m side tunnel wall with normal (+0.90, 0, -0.436).
  // - Patch 2 [38..58) x [10..30): underexposed dark void with only 4 isolated LAS pixels (< 6 neighbors).
  // - Patch 3 [66..86) x [10..30): bright textured glass (90..140) where LAS shoots through to 15.0 m.
  // - Patch 4 [10..30) x [60..80): overexposed clipped-white doorway (252, 252, 252) with true 12.0 m LAS.
  Image rgb = Image::Create(96, 96, 3, PixelType::U8, false);
  Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
  const Eigen::Vector3f n_front(0.0f, 0.0f, -1.0f);
  // Left tunnel wall faces +X and slightly toward camera (-Z): dot(n_side, n_front) = 0.436 < 0.50,
  // while on the left side of the image (x < cx) incidence -(r . n_side) ~ 0.62 >> 0.15.
  const Eigen::Vector3f n_side = Eigen::Vector3f(0.90f, 0.0f, -0.4358899f).normalized();
  const uint32_t code_front = encode_oct(n_front);
  const uint32_t code_side = encode_oct(n_side);
  std::vector<uint32_t> las_codes(size_t(96 * 96), code_front);

  for (int y = 0; y < 96; ++y) {
    for (int x = 0; x < 96; ++x) {
      const size_t i = size_t(y * 96 + x);
      uint8_t* p = &rgb.At<uint8_t>(y, x, 0);
      const uint8_t tex = uint8_t(((x + y) & 1) ? 145 : 115);
      p[0] = tex;
      p[1] = tex;
      p[2] = tex;
      las_depth.At<float>(y, x) = 3.5f;

      if (x >= 10 && x < 30 && y >= 10 && y < 30) {
        p[0] = 2;
        p[1] = 3;
        p[2] = 14;
        // True side tunnel wall plane: -(r . n_side) * d = 9.3 m -> d ~ 14..16 m, strictly coplanar!
        const float* rp = &lens.rays.At<float>(y, x, 0);
        const Eigen::Vector3f r(rp[0], rp[1], rp[2]);
        const float den = -(r.dot(n_side));
        las_depth.At<float>(y, x) = 9.3f / den;
        las_codes[i] = code_side;
      } else if (x >= 38 && x < 58 && y >= 10 && y < 30) {
        p[0] = 1;
        p[1] = 1;
        p[2] = 2;
        las_depth.At<float>(y, x) = 0.0f;
        las_codes[i] = 0u;
      } else if (x >= 66 && x < 86 && y >= 10 && y < 30) {
        const uint8_t gtex = uint8_t(((x ^ y) & 1) ? 135 : 95);
        p[0] = gtex;
        p[1] = gtex;
        p[2] = gtex;
        las_depth.At<float>(y, x) = 15.0f;
        las_codes[i] = code_front;
      } else if (x >= 10 && x < 30 && y >= 60 && y < 80) {
        p[0] = 252;
        p[1] = 252;
        p[2] = 252;
        las_depth.At<float>(y, x) = 12.0f;
        las_codes[i] = code_front;
      }
    }
  }
  // Place a small 2x2 isolated stray cluster (3 neighbors < 6) in the middle of Patch 2.
  for (int y = 19; y <= 20; ++y)
    for (int x = 47; x <= 48; ++x)
      las_depth.At<float>(y, x) = 14.0f;

  const Image blind = BuildPhotometricBlindMask(rgb);
  Require(blind.At<uint8_t>(20, 20) == 255, "Dark tunnel with blue haze must be marked blind");
  Require(blind.At<uint8_t>(20, 48) == 255, "Dark void must be marked blind");
  Require(blind.At<uint8_t>(20, 76) == 0, "Bright textured glass must NOT be marked blind");
  Require(blind.At<uint8_t>(70, 20) == 255, "Overexposed clipped-white doorway must be marked blind");
  Require(blind.At<uint8_t>(50, 50) == 0, "Normal sunlit rock must NOT be marked blind");

  const MonocularSsiResult res =
      EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes, true, blind);

  // Frame scale must stay anchored to the bright 3.5 m rock (a ~ 1.0), unaffected by 15 m blind hole.
  RequireNearScalar(res.aligned_scale, 1.0, 0.05,
                    "Blind pixels must not skew monocular LAS scale fit");
  // Patch 1 interior (20, 20): verified raw LAS preserved (> 10 m) AND normal replaced by n_side.
  Require(res.verified_las_depth.At<float>(20, 20) > 10.0f && res.depth_u16.At<uint16_t>(20, 20) >= 1311,
          "Dark-blind dense LiDAR tunnel wall must bypass monocular veto");
  const Eigen::Vector3d n_tunnel = decode_normal_rgb(&res.normal_rgb.At<uint8_t>(20, 20, 0));
  Require(n_tunnel.dot(n_side.cast<double>()) > 0.98,
          "Dark-blind coplanar LiDAR surfel normal must replace hallucinated monocular flat-wall normal");
  // Patch 2 isolated 2x2 cluster (19, 47): only 3 coherent neighbors < 6 -> MUST still be rejected.
  Require(res.verified_las_depth.At<float>(19, 47) == 0.0f,
          "Isolated sparse LiDAR returns in dark zone (< 6 neighbors) must stay rejected");
  // Patch 3 bright glass (20, 76): non-blind -> monocular depth ratio veto MUST still reject see-through.
  Require(res.verified_las_depth.At<float>(20, 76) == 0.0f,
          "Non-blind bright glass see-through must remain rejected by monocular depth veto");
  // Patch 4 overexposed doorway (70, 20): dense coherent 12 m LiDAR preserved.
  RequireNearScalar(res.verified_las_depth.At<float>(70, 20), 12.0, 1e-4,
                    "Overexposed blind dense LiDAR must bypass monocular veto");
  Require(res.report.at("las_alignment").at("blind_bypass_las_pixels").get<size_t>() > 200,
          "Report must record blind_bypass_las_pixels");
  Require(res.report.at("las_normal_fusion").at("blind_fused_pixels").get<size_t>() > 50,
          "Report must record blind_fused_pixels");

  // 2. BuildPhotometricBlindMask counterexamples, corners, and invalid-input errors:
  {
    Image ce = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        uint8_t* p = &ce.At<uint8_t>(y, x, 0);
        if (x < 10 && y < 10) {
          // Dark textured surface: Y <= 0.055, cmax <= 0.12, but 5x5 contrast C = (22-2)/255 = 0.078 > 0.050 -> NOT blind.
          const uint8_t v = uint8_t(((x + y) & 1) ? 22 : 2);
          p[0] = v; p[1] = v; p[2] = v;
        } else if (x >= 12 && x < 22 && y < 10) {
          // Dark saturated blue: Y = 0.0722 * (45/255) = 0.0127 <= 0.055, C = 0, but cmax = 45/255 = 0.176 > 0.12 -> NOT blind.
          p[0] = 0; p[1] = 0; p[2] = 45;
        } else if (x >= 12 && x < 22 && y >= 12 && y < 22) {
          // Bright textured white wall: cmin = 245/255 >= 0.96, but 5x5 contrast (255-245)/255 = 0.039 > 0.030 -> NOT blind.
          const uint8_t v = uint8_t(((x + y) & 1) ? 255 : 245);
          p[0] = v; p[1] = v; p[2] = v;
        } else {
          // Uniform dark corner at (0,31)/(31,31) -> blind.
          p[0] = 3; p[1] = 3; p[2] = 3;
        }
      }
    }
    const Image ce_blind = BuildPhotometricBlindMask(ce);
    Require(ce_blind.At<uint8_t>(5, 5) == 0, "Dark textured surface (C_5x5 > 0.05) must NOT be blind");
    Require(ce_blind.At<uint8_t>(5, 17) == 0, "Dark high-chroma pixel (cmax > 0.12) must NOT be blind");
    Require(ce_blind.At<uint8_t>(17, 17) == 0, "Bright textured white wall (C_5x5 > 0.03) must NOT be blind");
    Require(ce_blind.At<uint8_t>(31, 0) == 255 && ce_blind.At<uint8_t>(31, 31) == 255,
            "Uniform dark image corners must be handled safely without boundary artifacts");
    bool threw_bad_ch = false;
    try {
      (void)BuildPhotometricBlindMask(Image::Create(8, 8, 1, PixelType::U8, true));
    } catch (const std::runtime_error&) {
      threw_bad_ch = true;
    }
    Require(threw_bad_ch, "BuildPhotometricBlindMask must throw on non-3ch input");
  }

  // 3. Blind pixel with inverted/grazing LAS normal (-(n_las . r) < 0.08) must be rejected,
  //    and blind coplanar pixel with missing monocular normal (valid == 0) must still emit unit ns.
  {
    MonocularEstimate est_hole = est;
    est_hole.valid = Image::Create(64, 64, 1, PixelType::F32, false);
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x)
        est_hole.valid.At<float>(y, x) = (y < 32 && x < 32) ? 0.0f : 1.0f;

    std::vector<uint32_t> codes_inv = las_codes;
    const uint32_t code_back = encode_oct(Eigen::Vector3f(0.0f, 0.0f, 1.0f));  // facing away from camera!
    codes_inv[size_t(70 * 96 + 20)] = code_back;  // single inverted normal inside overexposed Patch 4

    const MonocularSsiResult res_hole = EncodeSupervisionMaps(
        lens, est_hole, allowed, &las_depth, &codes_inv, true, blind);
    Require(res_hole.verified_las_depth.At<float>(70, 20) == 0.0f,
            "Blind pixel with back-facing LAS normal (-(n.r) < 0.08) must be rejected");
    const Eigen::Vector3d n_filled = decode_normal_rgb(&res_hole.normal_rgb.At<uint8_t>(20, 20, 0));
    Require(n_filled.norm() > 0.95 && n_filled.dot(n_side.cast<double>()) > 0.98,
            "Blind coplanar LAS surfel must populate unit normal even when monocular has_normal == 0");
  }

  // 4. Critical regression guard: !las_aligned && blind_bypass_pixels >= 256.
  //    A large blind dark patch (> 40% of pixels) passes frame_depth_valid == true, while EVERY
  //    non-blind bright glass/background pixel MUST remain strictly 0 (never bypass depth veto!).
  {
    Image rgb_unaligned = Image::Create(96, 96, 3, PixelType::U8, false);
    Image las_unaligned = Image::Create(96, 96, 1, PixelType::F32, false);
    std::vector<uint32_t> codes_unaligned(size_t(96 * 96), code_front);
    for (int y = 0; y < 96; ++y) {
      for (int x = 0; x < 96; ++x) {
        uint8_t* p = &rgb_unaligned.At<uint8_t>(y, x, 0);
        if (x < 60 && y < 60) {
          p[0] = 2; p[1] = 2; p[2] = 4;
          las_unaligned.At<float>(y, x) = 15.0f;
        } else {
          // Bright textured non-blind glass/scene with scale mismatch (3.5 m vs 20 m -> a = 5.71 > 4.0 -> !las_aligned).
          const uint8_t t = uint8_t(((x + y) & 1) ? 160 : 120);
          p[0] = t; p[1] = t; p[2] = t;
          las_unaligned.At<float>(y, x) = 20.0f;
        }
      }
    }
    const Image blind_u = BuildPhotometricBlindMask(rgb_unaligned);
    const MonocularSsiResult res_u = EncodeSupervisionMaps(
        lens, est, allowed, &las_unaligned, &codes_unaligned, true, blind_u);
    Require(!res_u.report.at("las_alignment").at("las_aligned").get<bool>(),
            "Test setup requires las_aligned == false");
    Require(res_u.report.at("las_alignment").at("frame_depth_valid").get<bool>(),
            "Unaligned frame with >= 256 blind_bypass pixels and >= 25% verified ratio must remain valid");
    RequireNearScalar(res_u.verified_las_depth.At<float>(30, 30), 15.0, 1e-4,
                      "Blind pixels inside unaligned dark frame must retain verified LAS depth");
    Require(res_u.verified_las_depth.At<float>(80, 80) == 0.0f,
            "Non-blind pixels MUST NOT leak into verified_las when !las_aligned");
    Require(res_u.report.at("las_alignment").at("verified_las_pixels").get<size_t>() ==
                res_u.report.at("las_alignment").at("blind_bypass_las_pixels").get<size_t>(),
            "When !las_aligned, verified_las_pixels must equal blind_bypass_las_pixels");
  }
}

void TestOptimizationPlaneDepthGuardAndConsecutiveSeamAudit() {
  Camera cam;
  cam.width = 1200;
  cam.height = 1200;
  cam.params = {420.0, 420.0, 600.0, 600.0, 0.0, 0.0, 0.0, 0.0};
  const Eigen::Quaterniond q = Eigen::Quaterniond::Identity();

  // Subtest A: PlaneConstraint pulling a track_len=3 point toward z <= 0 must be protected by the
  // unified plane depth guard (zero depth-flip step failures; reports max_linear_solver_iterations).
  {
    Reconstruction m;
    m.cameras = {cam, cam};
    m.images.resize(4);
    std::vector<Eigen::Vector3d> nav(4);
    for (uint32_t i = 0; i < 4; ++i) {
      m.images[i].camera = 0;
      m.images[i].registered = true;
      nav[i] = Eigen::Vector3d(double(i) * 0.8, 0.0, 0.0);
      m.images[i].pose.Set(q, -(q * nav[i]));
    }
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> ux(-0.5, 3.0), uy(-1.5, 1.5), uz(1.5, 5.0);
    for (int k = 0; k < 80; ++k) {
      const Eigen::Vector3d pt = (k == 0) ? Eigen::Vector3d(1.2, 0.0, 1.2) : Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
      ModelPoint mp;
      mp.xyz = pt;
      for (uint32_t i = 0; i < 4; ++i) {
        const Eigen::Vector3d v = m.images[i].pose.Apply(pt);
        if (v.z() <= 0.2)
          continue;
        const Eigen::Vector2d px = cam.Project(v);
        if (px.x() < 20 || px.x() >= cam.width - 20 || px.y() < 20 || px.y() >= cam.height - 20)
          continue;
        const uint32_t fid = uint32_t(m.images[i].pixels.size());
        m.images[i].pixels.push_back(px);
        m.images[i].points.push_back(m.points.size());
        mp.track.push_back({i, fid});
      }
      if (mp.track.size() >= 3)
        m.points.push_back(std::move(mp));
    }
    // Adversarial plane constraint behind the cameras (z = -0.5) on track_len >= 3 point 0!
    std::vector<PlaneConstraint> planes = {
        {0, Eigen::Vector3d(1.2, 0.0, -0.5), Eigen::Vector3d(0.0, 0.0, 1.0), 0.008}};
    OptimizationOptions ba_opt;
    ba_opt.workers = 2;
    ba_opt.iterations = 20;
    ba_opt.planes = planes;
    ba_opt.navigation = nav;
    const Json rep = Optimize(m, {cam, cam}, "fixed", ba_opt);
    Require(rep.contains("max_linear_solver_iterations") &&
                rep.contains("cg_truncated_termination"),
            "Optimize report must expose CG budget and truncation fields");
    Require(!rep.at("cg_truncated_termination").get<bool>(),
            "Small direct solve must not set cg_truncated_termination");
    Require(m.points[0].xyz.z() > 0.01,
            "Plane depth guard must keep plane-constrained point in front of camera");
  }

  // Subtest B: AuditConsecutiveVisualSeams catches a 0.8 m torn seam in matches.bin and passes once repaired.
  {
    const fs::path tmp_dir = fs::temp_directory_path() / "geosunpre_test_seam_audit";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    const fs::path matches_file = tmp_dir / "matches.bin";

    constexpr uint32_t kN = 6;
    Scene scene;
    scene.cameras = {cam, cam};
    scene.images.resize(kN);
    Reconstruction m;
    m.cameras = {cam, cam};
    m.images.resize(kN);
    std::vector<Pose> gt_poses(kN);
    for (uint32_t i = 0; i < kN; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].name = "L/s_" + std::to_string(i) + "-L.JPG";
      scene.images[i].seconds = double(i);
      scene.images[i].pose_seconds = double(i);
      const Eigen::Vector3d c_gt(double(i), 0.0, 0.0);
      gt_poses[i].Set(q, -(q * c_gt));
      m.images[i].camera = 0;
      m.images[i].registered = true;
      // Tear at 2->3: shift frames 3..5 by +0.8 m!
      const Eigen::Vector3d c_torn = c_gt + (i >= 3 ? Eigen::Vector3d(0.8, 0.0, 0.0) : Eigen::Vector3d::Zero());
      m.images[i].pose.Set(q, -(q * c_torn));
    }
    std::mt19937 rng(321);
    std::uniform_real_distribution<double> ux(-1.0, 7.0), uy(-2.5, 2.5), uz(2.0, 6.0);
    std::vector<std::map<uint32_t, uint32_t>> gt_obs;
    for (int k = 0; k < 220; ++k) {
      const Eigen::Vector3d pt(ux(rng), uy(rng), uz(rng));
      std::map<uint32_t, uint32_t> om;
      for (uint32_t i = 0; i < kN; ++i) {
        const Eigen::Vector3d v = gt_poses[i].Apply(pt);
        if (v.z() <= 0.4)
          continue;
        const Eigen::Vector2d px = cam.Project(v);
        if (px.x() < 30 || px.x() >= cam.width - 30 || px.y() < 30 || px.y() >= cam.height - 30)
          continue;
        const uint32_t fid = uint32_t(m.images[i].pixels.size());
        m.images[i].pixels.push_back(px);
        m.images[i].points.push_back(NoPoint);
        om[i] = fid;
      }
      // Arm A = [0..2], Arm B = [3..5] (zero shared 3D points across 2->3!)
      std::vector<Observation> tr_a, tr_b;
      for (const auto& [im, fid] : om)
        (im < 3 ? tr_a : tr_b).push_back({im, fid});
      if (tr_a.size() >= 2) {
        const uint64_t pid = m.points.size();
        ModelPoint mp;
        mp.xyz = pt;
        mp.track = tr_a;
        for (const auto& o : tr_a)
          m.images[o.image].points[o.feature] = pid;
        m.points.push_back(std::move(mp));
      }
      if (tr_b.size() >= 2) {
        const uint64_t pid = m.points.size();
        ModelPoint mp;
        mp.xyz = pt + Eigen::Vector3d(0.8, 0.0, 0.0);
        mp.track = tr_b;
        for (const auto& o : tr_b)
          m.images[o.image].points[o.feature] = pid;
        m.points.push_back(std::move(mp));
      }
      gt_obs.push_back(std::move(om));
    }
    {
      MatchArchiveWriter writer(matches_file);
      for (uint32_t a = 0; a + 1 < kN; ++a) {
        MatchSet ms{a, a + 1, {}};
        for (const auto& om : gt_obs) {
          auto ia = om.find(a), ib = om.find(a + 1);
          if (ia != om.end() && ib != om.end())
            ms.matches.push_back({ia->second, ib->second, 0.9f});
        }
        writer.Append(ms);
      }
      writer.Flush();
    }

    const Json audit_torn = AuditConsecutiveVisualSeams(scene, m, matches_file, nullptr, 2, 0.20);
    Require(!audit_torn.at("passed").get<bool>(),
            "AuditConsecutiveVisualSeams must reject 0.8 m torn seam at 2->3");
    Require(audit_torn.at("severe_seams").get<size_t>() == 1,
            "AuditConsecutiveVisualSeams must report exactly 1 severe seam");
    Require(audit_torn.at("max_gap_m").get<double>() > 0.65,
            "AuditConsecutiveVisualSeams must measure ~0.8 m gap");

    // Repair frames 3..5 and Arm B points back to truth -> audit must now pass cleanly!
    for (uint32_t i = 3; i < kN; ++i)
      m.images[i].pose = gt_poses[i];
    for (auto& pt : m.points)
      if (!pt.track.empty() && pt.track[0].image >= 3)
        pt.xyz -= Eigen::Vector3d(0.8, 0.0, 0.0);
    const Json audit_clean = AuditConsecutiveVisualSeams(scene, m, matches_file, nullptr, 2, 0.20);
    Require(audit_clean.at("passed").get<bool>() &&
                audit_clean.at("severe_seams").get<size_t>() == 0,
            "Repaired trajectory must pass AuditConsecutiveVisualSeams");

    fs::remove_all(tmp_dir);
  }
}

void TestRigHeaderAndVerifiedPairSeamAudit() {
  Camera cam;
  cam.width = 1200;
  cam.height = 1200;
  cam.params = {420.0, 420.0, 600.0, 600.0, 0.0, 0.0, 0.0, 0.0};
  const Eigen::Quaterniond q = Eigen::Quaterniond::Identity();

  // Verify shared Rig API from sfm/rig.h (PredictCompanionPose + RigExtrinsic).
  {
    Reconstruction rm;
    rm.cameras = {cam, cam};
    rm.images.resize(8);
    Pose true_rig;
    true_rig.Set(Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY())),
                 Eigen::Vector3d(0.08, -0.01, 0.005));
    std::vector<RigFrame> frames;
    for (uint32_t f = 0; f < 4; ++f) {
      const uint32_t l = 2 * f, r = 2 * f + 1;
      rm.images[l].camera = 0;
      rm.images[l].registered = true;
      rm.images[r].camera = 1;
      rm.images[r].registered = true;
      const Eigen::Vector3d c_l(double(f), 0.2 * double(f), 0.0);
      rm.images[l].pose.Set(q, -(q * c_l));
      RigFrame rf{l, r, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()};
      rm.images[r].pose = PredictCompanionPose(rm.images[l].pose, true_rig, rf, true);
      frames.push_back(rf);
    }
    Pose est_rig;
    Require(RigExtrinsic(rm, frames, est_rig), "RigExtrinsic from sfm/rig.h must succeed");
    Require((est_rig.Translation() - true_rig.Translation()).norm() < 1e-6,
            "RigExtrinsic translation must match ground truth");
  }

  // Non-consecutive loop-revisit seam (dt = 20 s) torn by 0.65 m: AuditVerifiedPairSeams must catch
  // it without navigation/IMU or PGO, and pass once healed.
  constexpr uint32_t kN = 6;
  Scene scene;
  scene.cameras = {cam, cam};
  scene.images.resize(kN);
  Reconstruction m;
  m.cameras = {cam, cam};
  m.images.resize(kN);
  std::vector<Pose> gt_poses(kN);
  std::vector<Eigen::Vector3d> gt_c(kN);
  for (uint32_t i = 0; i < kN; ++i) {
    scene.images[i].id = i;
    scene.images[i].camera = 0;
    scene.images[i].name = "L/loop_" + std::to_string(i) + ".JPG";
    // Frames 0..2 at t=0..2 s; frames 3..5 revisit the same spot at t=20..22 s (non-consecutive dt=20 s!).
    scene.images[i].seconds = (i < 3) ? double(i) : (20.0 + double(i - 3));
    scene.images[i].pose_seconds = scene.images[i].seconds;
    gt_c[i] = Eigen::Vector3d(double(i % 3) * 0.8, 0.0, 0.0);
    gt_poses[i].Set(q, -(q * gt_c[i]));
    m.images[i].camera = 0;
    m.images[i].registered = true;
    const Eigen::Vector3d c_torn = gt_c[i] + (i >= 3 ? Eigen::Vector3d(0.65, 0.0, 0.0) : Eigen::Vector3d::Zero());
    m.images[i].pose.Set(q, -(q * c_torn));
  }
  std::mt19937 rng(654);
  std::uniform_real_distribution<double> ux(-1.0, 3.0), uy(-2.0, 2.0), uz(2.0, 6.0);
  std::vector<std::map<uint32_t, uint32_t>> obs;
  for (int k = 0; k < 220; ++k) {
    const Eigen::Vector3d pt(ux(rng), uy(rng), uz(rng));
    std::map<uint32_t, uint32_t> om;
    for (uint32_t i = 0; i < kN; ++i) {
      const Eigen::Vector3d v = gt_poses[i].Apply(pt);
      if (v.z() <= 0.4)
        continue;
      const Eigen::Vector2d px = cam.Project(v);
      if (px.x() < 30 || px.x() >= cam.width - 30 || px.y() < 30 || px.y() >= cam.height - 30)
        continue;
      const uint32_t fid = uint32_t(m.images[i].pixels.size());
      m.images[i].pixels.push_back(px);
      m.images[i].points.push_back(NoPoint);
      om[i] = fid;
    }
    std::vector<Observation> tr_a, tr_b;
    for (const auto& [im, fid] : om)
      (im < 3 ? tr_a : tr_b).push_back({im, fid});
    if (tr_a.size() >= 3) {
      const uint64_t pid = m.points.size();
      ModelPoint mp;
      mp.xyz = pt;
      mp.track = tr_a;
      for (const auto& o : tr_a)
        m.images[o.image].points[o.feature] = pid;
      m.points.push_back(std::move(mp));
    }
    if (tr_b.size() >= 3) {
      const uint64_t pid = m.points.size();
      ModelPoint mp;
      mp.xyz = pt + Eigen::Vector3d(0.65, 0.0, 0.0);
      mp.track = tr_b;
      for (const auto& o : tr_b)
        m.images[o.image].points[o.feature] = pid;
      m.points.push_back(std::move(mp));
    }
    obs.push_back(std::move(om));
  }
  Pair loop_pair;
  loop_pair.a = 1;
  loop_pair.b = 4;  // Revisiting same spot 20 s later
  loop_pair.relative.Set(q, Eigen::Vector3d::Zero());
  for (const auto& om : obs) {
    auto ia = om.find(1), ib = om.find(4);
    if (ia != om.end() && ib != om.end())
      loop_pair.inliers.push_back({ia->second, ib->second, 0.9f});
  }
  std::vector<Pair> pairs{loop_pair};

  const Json torn = AuditVerifiedPairSeams(scene, m, pairs, 2, 0.20);
  Require(!torn.at("passed").get<bool>() && torn.at("severe_seams").get<size_t>() == 1,
          "AuditVerifiedPairSeams must catch non-consecutive 0.65 m loop tear");
  Require(torn.at("max_gap_m").get<double>() > 0.50,
          "AuditVerifiedPairSeams must report ~0.65 m gap");

  for (uint32_t i = 3; i < kN; ++i)
    m.images[i].pose = gt_poses[i];
  for (auto& pt : m.points)
    if (!pt.track.empty() && pt.track[0].image >= 3)
      pt.xyz -= Eigen::Vector3d(0.65, 0.0, 0.0);
  const Json healed = AuditVerifiedPairSeams(scene, m, pairs, 2, 0.20);
  Require(healed.at("passed").get<bool>() && healed.at("severe_seams").get<size_t>() == 0,
          "Healed loop revisit must pass AuditVerifiedPairSeams");
}

void TestOptimizationSoftRigAndBodyRelativePosition() {
  Camera cam;
  cam.width = 1600;
  cam.height = 1600;
  cam.params = {520.0, 520.0, 800.0, 800.0, 0.0, 0.0, 0.0, 0.0};

  // Subtest 1: Soft RigPriorConfig (0.5 deg / 2 cm / Huber 2.5):
  //  - On a moving sync stereo block where L and R optically differ by 10 mm / 0.2 deg (mimicking
  //    展厅 global-shutter RS pose absorption), soft rig leaves optical poses within 3 mm of their
  //    RS-absorbed visual optimum.
  //  - On a zero-covisibility stationary L-R block perturbed by 4 deg / 10 cm, soft rig pulls L-R
  //    back within < 0.4 deg and < 1.5 cm.
  {
    constexpr uint32_t kFrames = 10;
    constexpr uint32_t kN = 2 * kFrames;
    const Eigen::Quaterniond q_l = Eigen::Quaterniond::Identity();
    const Eigen::Quaterniond q_r_true(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitY()));
    const Eigen::Vector3d baseline_w(0.0, 0.085, 0.0);
    Reconstruction m;
    m.cameras = {cam, cam};
    m.images.resize(kN);
    std::vector<Eigen::Vector3d> nav(kN);
    std::vector<Pose> vis_poses(kN);
    std::vector<RigFrame> frames;
    for (uint32_t f = 0; f < kFrames; ++f) {
      const uint32_t l = 2 * f, r = 2 * f + 1;
      m.images[l].camera = 0;
      m.images[r].camera = 1;
      m.images[l].registered = true;
      m.images[r].registered = true;
      const Eigen::Vector3d c_l(double(f) * 0.7, 0.0, 0.0);
      Eigen::Vector3d c_r = c_l + baseline_w;
      Eigen::Quaterniond qr = q_r_true;
      if (f == 2) {
        // Frame 2: true visual global-shutter RS pose offset (10 mm / 0.2 deg) on strong visual obs.
        c_r += Eigen::Vector3d(0.010, 0.0, 0.0);
        qr = (Eigen::Quaterniond(Eigen::AngleAxisd(0.2 * Pi / 180.0, Eigen::Vector3d::UnitZ())) * qr)
                 .normalized();
      }
      vis_poses[l].Set(q_l, -(q_l * c_l));
      vis_poses[r].Set(qr, -(qr * c_r));
      m.images[l].pose = vis_poses[l];
      m.images[r].pose = vis_poses[r];
      nav[l] = c_l;
      nav[r] = c_l + baseline_w;
      frames.push_back({l, r, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    }
    // Frames 7..9 R-side (images 15, 17, 19) form a zero-LR-covisibility cantilever block (sees
    // only R-only 3D points; zero shared points with L or earlier frames) rigid-perturbed by 4 deg
    // and 10 cm — exact model of Japan's sh_LR == 0 decoupled stationary block.
    const Eigen::Quaterniond q_pert(
        Eigen::AngleAxisd(4.0 * Pi / 180.0, Eigen::Vector3d::UnitX()));
    const Eigen::Vector3d t_pert(0.10, 0.0, 0.0);
    const Eigen::Vector3d pivot = vis_poses[15].Center();
    auto perturb_pt = [&](const Eigen::Vector3d& x) {
      return pivot + q_pert * (x - pivot) + t_pert;
    };
    auto perturb_pose = [&](const Pose& p) {
      const Eigen::Quaterniond qp = (p.Rotation() * q_pert.conjugate()).normalized();
      const Eigen::Vector3d cp = perturb_pt(p.Center());
      Pose out;
      out.Set(qp, -(qp * cp));
      return out;
    };
    for (uint32_t id : {15u, 17u, 19u})
      m.images[id].pose = perturb_pose(vis_poses[id]);

    std::mt19937 rng(2024);
    std::uniform_real_distribution<double> ux(-1.0, 8.0), uy(-2.5, 2.5), uz(2.0, 6.0);
    for (int k = 0; k < 400; ++k) {
      const Eigen::Vector3d pt(ux(rng), uy(rng), uz(rng));
      ModelPoint mp;
      mp.xyz = pt;
      for (uint32_t id = 0; id < kN; ++id) {
        if (id == 15 || id == 17 || id == 19)
          continue;
        const Eigen::Vector3d v = vis_poses[id].Apply(pt);
        if (v.z() <= 0.4)
          continue;
        const Eigen::Vector2d px = cam.Project(v);
        if (px.x() < 30 || px.x() >= cam.width - 30 || px.y() < 30 || px.y() >= cam.height - 30)
          continue;
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(m.points.size());
        mp.track.push_back({id, fid});
      }
      if (mp.track.size() >= 3)
        m.points.push_back(std::move(mp));
    }
    // Add 40 R-only 3D points observed exclusively by the decoupled cantilever {15, 17, 19}
    // (zero internal reprojection error in the perturbed cantilever frame, zero shared L-R tracks).
    std::uniform_real_distribution<double> ux_r(3.5, 7.5);
    for (int k = 0; k < 40; ++k) {
      const Eigen::Vector3d pt_gt(ux_r(rng), uy(rng), uz(rng));
      ModelPoint mp;
      mp.xyz = perturb_pt(pt_gt);
      for (uint32_t id : {15u, 17u, 19u}) {
        const Eigen::Vector3d v = vis_poses[id].Apply(pt_gt);
        if (v.z() <= 0.4)
          continue;
        const Eigen::Vector2d px = cam.Project(v);
        if (px.x() < 30 || px.x() >= cam.width - 30 || px.y() < 30 || px.y() >= cam.height - 30)
          continue;
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(m.points.size());
        mp.track.push_back({id, fid});
      }
      if (mp.track.size() >= 3)
        m.points.push_back(std::move(mp));
    }

    OptimizationOptions opt;
    opt.workers = 2;
    opt.iterations = 80;
    opt.navigation = nav;
    opt.frames = frames;
    opt.rig_config = SoftSfMRigConfig();
    const Json rep = Optimize(m, {cam, cam}, "fixed", opt);
    Require(rep.at("converged").get<bool>(), "Soft-rig BA did not converge");
    Require(rep.at("rig_frames").get<size_t>() == kFrames,
            "Soft-rig BA must attach all rig frames");
    // Frame 2-R optical RS offset (10 mm) must NOT be crushed (> 7 mm retained, < 3 mm shift).
    const double f2_shift = (m.images[5].pose.Center() - vis_poses[5].Center()).norm();
    Require(f2_shift < 0.003,
            "Soft rig crushed global-shutter RS pose difference on frame 2-R by " +
                std::to_string(f2_shift) + " m");
    // Frame 7-R perturbed by 4 deg / 10 cm must be pulled cleanly back to true rig.
    const double f7_pos_err =
        ((m.images[15].pose.Center() - m.images[14].pose.Center()) - baseline_w).norm();
    const double f7_rot_err =
        m.images[15].pose.Rotation().angularDistance(q_r_true) * 180.0 / Pi;
    Require(f7_pos_err < 0.015 && f7_rot_err < 0.4,
            "Soft rig failed to restore decoupled frame 7-R: pos=" + std::to_string(f7_pos_err) +
                " m, rot=" + std::to_string(f7_rot_err) + " deg");
  }

  // Subtest 2: BodyRelativePositionPrior stays zero-bias under a 3-deg smooth SLAM yaw bend (>1.5 m).
  {
    constexpr uint32_t kN = 30;
    Scene scene;
    scene.cameras = {cam, cam};
    scene.images.resize(kN);
    Reconstruction m;
    m.cameras = {cam, cam};
    m.images.resize(kN);
    ImuPriorContext imu;
    imu.available = true;
    imu.verified = {true, false};
    imu.boresight[0] = Eigen::Matrix3d::Identity();
    imu.body_rotation.resize(kN);
    std::vector<Eigen::Vector3d> bent_nav(kN, Eigen::Vector3d::Zero());
    for (uint32_t i = 0; i < kN; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].seconds = double(i);
      scene.images[i].pose_seconds = double(i);
      const Eigen::Vector3d c_true(double(i), 0.0, 0.0);
      const Eigen::Quaterniond q_true = Eigen::Quaterniond::Identity();
      m.images[i].camera = 0;
      m.images[i].registered = true;
      m.images[i].pose.Set(q_true, -(q_true * c_true));
      // Bent SLAM smoothly yaws by 0.25 deg/frame -> 7.25 deg total (~1.8 m lateral bend),
      // while body IMU records the same yaw bend so body-frame displacement equals true (1, 0, 0)!
      const double yaw = (0.25 * Pi / 180.0) * double(i);
      const Eigen::Quaterniond q_bend(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
      imu.body_rotation[i] = q_bend;  // R_b2w_nav = q_bend
      if (i > 0) {
        const double yaw_prev = (0.25 * Pi / 180.0) * double(i - 1);
        const Eigen::Quaterniond q_prev(Eigen::AngleAxisd(yaw_prev, Eigen::Vector3d::UnitZ()));
        bent_nav[i] = bent_nav[i - 1] + q_prev * Eigen::Vector3d(1.0, 0.0, 0.0);
      }
    }
    Require((bent_nav.back() - Eigen::Vector3d(double(kN - 1), 0.0, 0.0)).norm() > 1.5,
            "Test setup requires >1.5 m bent SLAM drift");
    const auto body_priors = BuildBodyRelativePositionPriors(scene, m, bent_nav, imu);
    Require(body_priors.size() == kN - 1, "Expected kN-1 body relative position priors");
    for (const auto& bp : body_priors) {
      const Eigen::Vector3d actual_cam_a =
          m.images[bp.a].pose.Rotation() *
          (m.images[bp.b].pose.Center() - m.images[bp.a].pose.Center());
      Require((actual_cam_a - bp.delta_cam_a).norm() < 1e-6,
              "BodyRelativePositionPrior must have zero bias under bent SLAM yaw drift");
    }
  }
}

void TestShutterProbabilisticVelocityStationaryAndAccel() {
  Camera cam;
  cam.width = 1600;
  cam.height = 1600;
  cam.params = {520.0, 520.0, 800.0, 800.0, 0.0, 0.0, 0.0, 0.0};
  const Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  constexpr double kTrueReadout = 0.025;  // 25 ms along rows

  // Subtest 1: 16 stationary frames over 0.37 m near gravel + 24 moving frames (0.8 m/s).
  // Inject 0.15 m/s fake GNSS velocity drift on stationary frames; probabilistic 13D BA must
  // collapse stationary posterior velocity < 0.025 m/s, keep stationary median reproj < 0.5 px,
  // and recover unbiased global readout within 1.5 ms.
  {
    constexpr uint32_t kStill = 16, kMove = 24, kN = kStill + kMove;
    constexpr double kDt = 0.5;
    Scene scene;
    scene.cameras = {cam, cam};
    scene.images.resize(kN);
    Reconstruction model;
    model.cameras = {cam, cam};
    model.images.resize(kN);
    std::vector<Eigen::Vector3d> nav(kN);
    std::vector<Eigen::Vector3d> gt_v_world(kN, Eigen::Vector3d::Zero());
    ShutterMotion gt_motion;
    gt_motion.axis = 1;
    gt_motion.readout = {kTrueReadout, kTrueReadout};
    gt_motion.rotation.assign(kN, Eigen::Vector3d::Zero());
    gt_motion.velocity.assign(kN, Eigen::Vector3d::Zero());

    // Physically continuous trajectory: stationary i=0..15 (c=0, v=0), smooth accel ramp at i=16
    // (v=0.4 m/s, c=0.10 m) and i=17..39 (v=0.8 m/s, c advances by 0.4 m/frame), so c(t) = int v dt.
    double cx = 0.0;
    for (uint32_t i = 0; i < kN; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].seconds = double(i) * kDt;
      scene.images[i].pose_seconds = scene.images[i].seconds;
      model.images[i].camera = 0;
      model.images[i].registered = true;
      double vx = 0.0;
      if (i == kStill)
        vx = 0.4;
      else if (i > kStill)
        vx = 0.8;
      if (i > 0) {
        const double vx_prev = gt_v_world[i - 1].x();
        cx += 0.5 * (vx_prev + vx) * kDt;
      }
      Eigen::Vector3d c(cx, 0.0, 0.0);
      if (i < kStill)
        c.x() += 0.0005 * std::sin(double(i));
      gt_v_world[i] = Eigen::Vector3d(vx, 0.0, 0.0);
      nav[i] = c;
      model.images[i].pose.Set(q, -(q * c));
      gt_motion.velocity[i] = q * gt_v_world[i];
    }

    // Generate near gravel points (z = 0.37..0.9 m) + mid-range structure (z = 1.5..5.0 m).
    std::mt19937 rng(31415);
    std::uniform_real_distribution<double> ux(-0.5, 11.0), uy(-1.5, 1.5), uz_mid(1.5, 5.0);
    std::uniform_real_distribution<double> ux_near(-0.35, 0.55), uy_near(-0.35, 0.35),
        uz_near(0.37, 0.65);
    auto add_pts = [&](int count, bool near_gravel) {
      for (int k = 0; k < count; ++k) {
        const Eigen::Vector3d pt = near_gravel ? Eigen::Vector3d(ux_near(rng), uy_near(rng), uz_near(rng))
                                               : Eigen::Vector3d(ux(rng), uy(rng), uz_mid(rng));
        ModelPoint mp;
        mp.xyz = pt;
        for (uint32_t i = 0; i < kN; ++i) {
          const Eigen::Vector3d v_ref = model.images[i].pose.Apply(pt);
          if (v_ref.z() <= 0.25)
            continue;
          // Fixed-point solve for rolling-shutter pixel projection.
          double s = 0.0;
          Eigen::Vector2d px = Eigen::Vector2d::Zero();
          bool ok = true;
          for (int it = 0; it < 5; ++it) {
            const Eigen::Vector3d v_exp = gt_motion.Apply(i, 0, s, v_ref);
            if (v_exp.z() <= 0.20) {
              ok = false;
              break;
            }
            px = cam.Project(v_exp);
            s = gt_motion.Fraction(cam, px);
          }
          if (!ok || px.x() < 40 || px.x() >= cam.width - 40 || px.y() < 40 ||
              px.y() >= cam.height - 40)
            continue;
          const uint32_t fid = uint32_t(model.images[i].pixels.size());
          model.images[i].pixels.push_back(px);
          model.images[i].points.push_back(model.points.size());
          mp.track.push_back({i, fid});
        }
        if (mp.track.size() >= 3)
          model.points.push_back(std::move(mp));
      }
    };
    add_pts(180, true);
    add_pts(350, false);

    // Build noisy ENH priors: inject 0.15 m/s fake GNSS drift on ALL stationary frames!
    ShutterMotion solve_motion = gt_motion;
    solve_motion.readout = {0.0, 0.0};
    std::vector<ShutterVelocityPrior> vel_priors;
    std::vector<KinematicVelocityPair> kin_pairs;
    for (uint32_t i = 0; i < kN; ++i) {
      Eigen::Vector3d v_enh = gt_v_world[i];
      if (i < kStill)
        v_enh = Eigen::Vector3d(-0.15, 0.04, 0.0);  // Fake GNSS drift like Japan 00273-R!
      solve_motion.velocity[i] = q * v_enh;
      vel_priors.push_back({i, v_enh, 0.035});
      if (i + 1 < kN)
        kin_pairs.push_back({i, i + 1, kDt});
    }

    OptimizationOptions opt;
    opt.workers = 2;
    opt.iterations = 80;
    opt.navigation = nav;
    opt.shutter = &solve_motion;
    opt.shutter_velocities = vel_priors;
    opt.kinematic_pairs = kin_pairs;
    const Json rep = Optimize(model, {cam, cam}, "fixed", opt);
    Require(rep.at("converged").get<bool>(), "Probabilistic shutter BA did not converge");
    RequireNearScalar(solve_motion.readout[0], kTrueReadout, 0.0015,
                      "Probabilistic shutter BA readout drifted");
    double max_still_speed = 0.0;
    std::vector<double> still_errs;
    for (uint32_t i = 0; i < kStill; ++i) {
      max_still_speed = std::max(max_still_speed, solve_motion.velocity[i].norm());
      for (uint32_t f = 0; f < model.images[i].points.size(); ++f) {
        const uint64_t pid = model.images[i].points[f];
        if (pid != NoPoint)
          still_errs.push_back(ShutterError(model, solve_motion, {i, f}, model.points[pid].xyz));
      }
    }
    Require(max_still_speed < 0.025,
            "Stationary posterior speed must collapse < 0.025 m/s, got " +
                std::to_string(max_still_speed));
    Require(!still_errs.empty() && Quantile(still_errs, 0.5) < 0.5,
            "Stationary near-gravel median reprojection must be < 0.5 px, got " +
                std::to_string(Quantile(still_errs, 0.5)));
  }

  // Subtest 2: Constant-acceleration start/stop trajectory (a = +-1.0 m/s^2) + Review Focus #3
  // degenerate inputs (1 non-finite ENH velocity + 1 isolated frame with dt=10 s).
  {
    constexpr uint32_t kN = 32;
    constexpr double kDt = 0.4;
    Scene scene;
    scene.cameras = {cam, cam};
    scene.images.resize(kN);
    Reconstruction model;
    model.cameras = {cam, cam};
    model.images.resize(kN);
    std::vector<Eigen::Vector3d> nav(kN);
    std::vector<Eigen::Vector3d> gt_v_world(kN);
    ShutterMotion gt_motion;
    gt_motion.axis = 1;
    gt_motion.readout = {kTrueReadout, kTrueReadout};
    gt_motion.rotation.assign(kN, Eigen::Vector3d::Zero());
    gt_motion.velocity.assign(kN, Eigen::Vector3d::Zero());

    // Exact quadratic accel for i in [0..15] (v: 0 -> 1.6 m/s) then brake [16..31] (1.6 -> 0 m/s).
    double x = 0.0, v = 0.0;
    for (uint32_t i = 0; i < kN; ++i) {
      const double a = (i < 16) ? 0.25 : -0.25;
      if (i > 0) {
        const double a_prev = (i - 1 < 16) ? 0.25 : -0.25;
        x += v * kDt + 0.5 * a_prev * kDt * kDt;
        v += a_prev * kDt;
      }
      (void)a;
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].seconds = (i == kN - 1) ? (double(i - 1) * kDt + 10.0) : (double(i) * kDt);
      scene.images[i].pose_seconds = scene.images[i].seconds;
      model.images[i].camera = 0;
      model.images[i].registered = true;
      nav[i] = Eigen::Vector3d(x, 0.0, 0.0);
      gt_v_world[i] = Eigen::Vector3d(v, 0.0, 0.0);
      model.images[i].pose.Set(q, -(q * nav[i]));
      gt_motion.velocity[i] = q * gt_v_world[i];
    }

    std::mt19937 rng(27182);
    std::uniform_real_distribution<double> ux(-1.0, x + 2.0), uy(-2.0, 2.0), uz(1.5, 5.5);
    for (int k = 0; k < 420; ++k) {
      const Eigen::Vector3d pt(ux(rng), uy(rng), uz(rng));
      ModelPoint mp;
      mp.xyz = pt;
      for (uint32_t i = 0; i < kN; ++i) {
        const Eigen::Vector3d v_ref = model.images[i].pose.Apply(pt);
        if (v_ref.z() <= 0.3)
          continue;
        double s = 0.0;
        Eigen::Vector2d px = Eigen::Vector2d::Zero();
        bool ok = true;
        for (int it = 0; it < 5; ++it) {
          const Eigen::Vector3d v_exp = gt_motion.Apply(i, 0, s, v_ref);
          if (v_exp.z() <= 0.2) {
            ok = false;
            break;
          }
          px = cam.Project(v_exp);
          s = gt_motion.Fraction(cam, px);
        }
        if (!ok || px.x() < 40 || px.x() >= cam.width - 40 || px.y() < 40 ||
            px.y() >= cam.height - 40)
          continue;
        const uint32_t fid = uint32_t(model.images[i].pixels.size());
        model.images[i].pixels.push_back(px);
        model.images[i].points.push_back(model.points.size());
        mp.track.push_back({i, fid});
      }
      if (mp.track.size() >= 3)
        model.points.push_back(std::move(mp));
    }

    ShutterMotion solve_motion = gt_motion;
    solve_motion.readout = {0.0, 0.0};
    std::vector<ShutterVelocityPrior> vel_priors;
    std::vector<KinematicVelocityPair> kin_pairs;
    std::normal_distribution<double> vnoise(0.0, 0.025);
    for (uint32_t i = 0; i < kN; ++i) {
      Eigen::Vector3d v_enh = gt_v_world[i] + Eigen::Vector3d(vnoise(rng), vnoise(rng), 0.0);
      if (i == 10) {
        // Review Focus #3: non-finite ENH velocity must be handled cleanly without NaN.
        v_enh = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
        solve_motion.velocity[i] = Eigen::Vector3d::Zero();
      } else {
        solve_motion.velocity[i] = q * v_enh;
      }
      vel_priors.push_back({i, v_enh, 0.035});
      if (i + 1 < kN) {
        const double dt = scene.images[i + 1].seconds - scene.images[i].seconds;
        if (dt >= 0.05 && dt <= 2.5)
          kin_pairs.push_back({i, i + 1, dt});
      }
    }

    OptimizationOptions opt;
    opt.workers = 2;
    opt.iterations = 80;
    opt.navigation = nav;
    opt.shutter = &solve_motion;
    opt.shutter_velocities = vel_priors;
    opt.kinematic_pairs = kin_pairs;
    const Json rep = Optimize(model, {cam, cam}, "fixed", opt);
    Require(rep.at("converged").get<bool>(), "Accel probabilistic shutter BA did not converge");
    RequireNearScalar(solve_motion.readout[0], kTrueReadout, 0.0015,
                      "Accel trajectory readout must stay unbiased within 1.5 ms");
    double sum_err = 0.0;
    for (uint32_t i = 0; i < kN; ++i) {
      Require(solve_motion.velocity[i].allFinite(), "Posterior velocity must be finite");
      if (i < kN - 1)
        sum_err += (solve_motion.velocity[i] - gt_motion.velocity[i]).norm();
    }
    Require(sum_err / double(kN - 1) < 0.05,
            "Mean velocity error on constant-accel trajectory must be < 0.05 m/s, got " +
                std::to_string(sum_err / double(kN - 1)));
  }

  // Subtest 3: 1 Hz curved walking trajectory (dt = 1.0 s, 25 deg/s turn) where 1-second chord
  // velocity differs from true instantaneous velocity by ~0.25 m/s. Probabilistic shutter BA must
  // preserve instantaneous ENH velocity without shrinking it or inflating readout_s.
  {
    constexpr uint32_t kN = 28;
    constexpr double kDt = 1.0;
    constexpr double kR = 2.5;
    constexpr double kOmega = 0.42;  // rad/s -> speed = 1.05 m/s, ~24 deg/frame turn
    Scene scene;
    scene.cameras = {cam, cam};
    scene.images.resize(kN);
    Reconstruction model;
    model.cameras = {cam, cam};
    model.images.resize(kN);
    std::vector<Eigen::Vector3d> nav(kN);
    std::vector<Eigen::Vector3d> gt_v_world(kN);
    ShutterMotion gt_motion;
    gt_motion.axis = 1;
    gt_motion.readout = {kTrueReadout, kTrueReadout};
    gt_motion.rotation.assign(kN, Eigen::Vector3d::Zero());
    gt_motion.velocity.assign(kN, Eigen::Vector3d::Zero());
    for (uint32_t i = 0; i < kN; ++i) {
      const double t = double(i) * kDt;
      const double th = kOmega * t;
      const Eigen::Vector3d c(kR * std::cos(th), 0.0, kR * std::sin(th));
      const Eigen::Vector3d vw(-kR * kOmega * std::sin(th), 0.0, kR * kOmega * std::cos(th));
      const Eigen::Quaterniond qi(Eigen::AngleAxisd(-th * 0.3, Eigen::Vector3d::UnitY()));
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].seconds = t;
      scene.images[i].pose_seconds = t;
      model.images[i].camera = 0;
      model.images[i].registered = true;
      nav[i] = c;
      gt_v_world[i] = vw;
      model.images[i].pose.Set(qi, -(qi * c));
      gt_motion.velocity[i] = qi * vw;
    }
    std::mt19937 rng(98765);
    std::uniform_real_distribution<double> ua(0.0, 2.0 * Pi), uy(-2.0, 2.0), ur(5.0, 8.0);
    for (int k = 0; k < 450; ++k) {
      const double a = ua(rng), r = ur(rng);
      const Eigen::Vector3d pt(r * std::cos(a), uy(rng), r * std::sin(a));
      ModelPoint mp;
      mp.xyz = pt;
      for (uint32_t i = 0; i < kN; ++i) {
        const Eigen::Vector3d v_ref = model.images[i].pose.Apply(pt);
        if (v_ref.z() <= 0.4)
          continue;
        double s = 0.0;
        Eigen::Vector2d px = Eigen::Vector2d::Zero();
        bool ok = true;
        for (int it = 0; it < 5; ++it) {
          const Eigen::Vector3d v_exp = gt_motion.Apply(i, 0, s, v_ref);
          if (v_exp.z() <= 0.25) {
            ok = false;
            break;
          }
          px = cam.Project(v_exp);
          s = gt_motion.Fraction(cam, px);
        }
        if (!ok || px.x() < 40 || px.x() >= cam.width - 40 || px.y() < 40 ||
            px.y() >= cam.height - 40)
          continue;
        const uint32_t fid = uint32_t(model.images[i].pixels.size());
        model.images[i].pixels.push_back(px);
        model.images[i].points.push_back(model.points.size());
        mp.track.push_back({i, fid});
      }
      if (mp.track.size() >= 3)
        model.points.push_back(std::move(mp));
    }
    ShutterMotion solve_motion = gt_motion;
    solve_motion.readout = {0.0, 0.0};
    std::vector<ShutterVelocityPrior> vel_priors;
    std::vector<KinematicVelocityPair> kin_pairs;
    for (uint32_t i = 0; i < kN; ++i) {
      vel_priors.push_back({i, gt_v_world[i], 0.035});
      if (i + 1 < kN)
        kin_pairs.push_back({i, i + 1, kDt});
    }
    OptimizationOptions opt;
    opt.workers = 2;
    opt.iterations = 80;
    opt.navigation = nav;
    opt.shutter = &solve_motion;
    opt.shutter_velocities = vel_priors;
    opt.kinematic_pairs = kin_pairs;
    const Json rep = Optimize(model, {cam, cam}, "fixed", opt);
    Require(rep.at("converged").get<bool>(), "1Hz curved walking shutter BA did not converge");
    RequireNearScalar(solve_motion.readout[0], kTrueReadout, 0.0015,
                      "1Hz curved walking readout must stay unbiased within 1.5 ms");
    std::vector<double> v_errs;
    for (uint32_t i = 0; i < kN; ++i)
      v_errs.push_back((solve_motion.velocity[i] - gt_motion.velocity[i]).norm());
    Require(Quantile(v_errs, 0.5) < 0.03,
            "1Hz curved walking median velocity drift must stay < 0.03 m/s, got " +
                std::to_string(Quantile(v_errs, 0.5)));
  }
}

void TestExplicitSchurBorderedClusterPrecondSpdAndParity() {
  using namespace geosun_ceres;

  // Helper: build an SPD block matrix with n_pose blocks of size d_pose + n_glob blocks of size
  // d_glob, chain-coupled along poses and globally coupled to G with strength `couple_scale`.
  auto build_block_spd = [](int n_pose, int d_pose, int n_glob, int d_glob, double couple_scale,
                            double diag_reg, double chain_scale,
                            std::vector<int>& block_sizes, std::vector<int>& block_pos,
                            std::vector<BlockEntry>& upper_entries, Eigen::MatrixXd& dense_S) {
    const int n_blocks = n_pose + n_glob;
    block_sizes.resize(n_blocks);
    block_pos.resize(n_blocks);
    int N = 0;
    for (int i = 0; i < n_blocks; ++i) {
      block_sizes[i] = (i < n_pose) ? d_pose : d_glob;
      block_pos[i] = N;
      N += block_sizes[i];
    }
    dense_S = Eigen::MatrixXd::Zero(N, N);
    // Construct SPD via sum of local factor Gram matrices (chain pairs + global coupling).
    std::mt19937 rng(424242);
    std::normal_distribution<double> nd(0.0, 1.0);
    // Weak LM damping on all blocks, plus gauge pin on pose block 0 (like real BA).
    for (int i = 0; i < n_blocks; ++i) {
      const int s = block_sizes[i], p = block_pos[i];
      const double d = (i == 0) ? 10.0 : diag_reg;
      dense_S.block(p, p, s, s) += d * Eigen::MatrixXd::Identity(s, s);
    }
    // Strong differential chain + loop edges among pose blocks (low-frequency ring modes)
    for (int i = 0; i < n_pose; ++i) {
      const int j = (i + 1) % n_pose;
      const int lo = std::min(i, j), hi = std::max(i, j);
      Eigen::MatrixXd J(d_pose, 2 * d_pose);
      J.leftCols(d_pose) = Eigen::MatrixXd::Identity(d_pose, d_pose) * chain_scale;
      J.rightCols(d_pose) = -Eigen::MatrixXd::Identity(d_pose, d_pose) * chain_scale;
      for (int r = 0; r < d_pose; ++r)
        for (int c = 0; c < 2 * d_pose; ++c)
          J(r, c) += nd(rng) * (0.05 * chain_scale);
      const Eigen::MatrixXd G = J.transpose() * J;
      dense_S.block(block_pos[lo], block_pos[lo], d_pose, d_pose) += G.topLeftCorner(d_pose, d_pose);
      dense_S.block(block_pos[hi], block_pos[hi], d_pose, d_pose) +=
          G.bottomRightCorner(d_pose, d_pose);
      dense_S.block(block_pos[lo], block_pos[hi], d_pose, d_pose) += G.topRightCorner(d_pose, d_pose);
      dense_S.block(block_pos[hi], block_pos[lo], d_pose, d_pose) +=
          G.bottomLeftCorner(d_pose, d_pose);
    }
    // Consistent low-rank global block coupling (shared intrinsics coupling across all poses)
    if (n_glob > 0 && couple_scale > 0.0) {
      for (int gi = 0; gi < n_glob; ++gi) {
        const int gblk = n_pose + gi;
        const int rdim = 2;
        Eigen::MatrixXd Jp_base(rdim, d_pose), Jg_base(rdim, d_glob);
        for (int r = 0; r < rdim; ++r) {
          for (int c = 0; c < d_pose; ++c)
            Jp_base(r, c) = nd(rng) * couple_scale;
          for (int c = 0; c < d_glob; ++c)
            Jg_base(r, c) = nd(rng) * couple_scale;
        }
        for (int i = 0; i < n_pose; ++i) {
          Eigen::MatrixXd Jp = Jp_base, Jg = Jg_base;
          for (int r = 0; r < rdim; ++r)
            for (int c = 0; c < d_glob; ++c)
              Jg(r, c) += nd(rng) * (0.1 * couple_scale);
          dense_S.block(block_pos[i], block_pos[i], d_pose, d_pose) += Jp.transpose() * Jp;
          dense_S.block(block_pos[gblk], block_pos[gblk], d_glob, d_glob) += Jg.transpose() * Jg;
          dense_S.block(block_pos[i], block_pos[gblk], d_pose, d_glob) += Jp.transpose() * Jg;
          dense_S.block(block_pos[gblk], block_pos[i], d_glob, d_pose) += Jg.transpose() * Jp;
        }
      }
    }
    upper_entries.clear();
    for (int rb = 0; rb < n_blocks; ++rb) {
      for (int cb = rb; cb < n_blocks; ++cb) {
        const Eigen::MatrixXd blk =
            dense_S.block(block_pos[rb], block_pos[cb], block_sizes[rb], block_sizes[cb]);
        if (rb == cb || blk.norm() > 1e-12)
          upper_entries.push_back({rb, cb, blk});
      }
    }
  };

  auto check_precond_spd = [](const BorderedClusterJacobiCore& pc, int N) {
    std::mt19937 rng(9876);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int t = 0; t < 20; ++t) {
      Eigen::VectorXd r(N);
      for (int i = 0; i < N; ++i)
        r[i] = nd(rng);
      Eigen::VectorXd z = Eigen::VectorXd::Zero(N);
      pc.ApplyCpu(r.data(), z.data());
      Require(z.allFinite(), "Preconditioner output must be finite");
      const double qf = r.dot(z);
      Require(qf > 0.0, "Preconditioner M^{-1} must be strictly SPD, got r^T z = " +
                            std::to_string(qf));
      // Symmetry check: y^T M^{-1} x == x^T M^{-1} y
      Eigen::VectorXd r2(N), z2 = Eigen::VectorXd::Zero(N);
      for (int i = 0; i < N; ++i)
        r2[i] = nd(rng);
      pc.ApplyCpu(r2.data(), z2.data());
      Require(std::abs(r2.dot(z) - r.dot(z2)) <= 1e-10 * std::max(1.0, r.norm() * z2.norm()),
              "Preconditioner M^{-1} must be symmetric");
    }
  };

  // Case 1 (Review Focus #4): g = 0 (BA fixed, no global blocks) -> pure cluster-Jacobi, SPD.
  {
    std::vector<int> sizes, pos;
    std::vector<BlockEntry> entries;
    Eigen::MatrixXd S;
    build_block_spd(40, 6, 0, 0, 0.0, 0.2, 2.0, sizes, pos, entries, S);
    BorderedClusterJacobiCore pc;
    pc.BuildStructure(sizes, pos, entries, 96);
    Require(pc.GlobalDim() == 0, "BA fixed case must detect 0 global dim");
    Require(pc.NumClusters() >= 2, "40 pose blocks must partition into >=2 clusters");
    pc.UpdateValues(entries, 2);
    check_precond_spd(pc, int(S.rows()));
  }

  // Case 2: Realistic ill-conditioned BA loop + global intrinsics (g = 16) -> detects G,
  // strictly SPD, and cuts PCG iterations >= 3x vs plain block-diagonal Jacobi!
  {
    std::vector<int> sizes, pos;
    std::vector<BlockEntry> entries;
    Eigen::MatrixXd S;
    build_block_spd(80, 6, 2, 8, 1.0, 1e-3, 10.0, sizes, pos, entries, S);
    BorderedClusterJacobiCore pc;
    pc.BuildStructure(sizes, pos, entries, 96);
    Require(pc.GlobalDim() == 16, "Must detect 16 global dims (2 x 8 intrinsics)");
    pc.UpdateValues(entries, 2);
    check_precond_spd(pc, int(S.rows()));

    // Compare PCG iterations: Bordered Cluster-Jacobi vs plain 6x6 block-Jacobi.
    const int N = int(S.rows());
    Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(N, -1.0, 1.0);
    auto run_pcg = [&](auto apply_m_inv) {
      Eigen::VectorXd x = Eigen::VectorXd::Zero(N);
      Eigen::VectorXd r = rhs, z = Eigen::VectorXd::Zero(N);
      apply_m_inv(r, z);
      Eigen::VectorXd p = z;
      double rz = r.dot(z);
      const double tol = 1e-8 * rhs.norm();
      int it = 0;
      for (; it < 1000; ++it) {
        if (r.norm() <= tol)
          break;
        const Eigen::VectorXd Ap = S * p;
        const double alpha = rz / p.dot(Ap);
        x += alpha * p;
        r -= alpha * Ap;
        z.setZero();
        apply_m_inv(r, z);
        const double rz_new = r.dot(z);
        p = z + (rz_new / rz) * p;
        rz = rz_new;
      }
      return it;
    };
    const int it_bcj = run_pcg([&](const Eigen::VectorXd& r, Eigen::VectorXd& z) {
      pc.ApplyCpu(r.data(), z.data());
    });
    // Build plain block-diagonal Jacobi inverse for comparison
    std::vector<Eigen::MatrixXd> diag_inv(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i)
      diag_inv[i] = S.block(pos[i], pos[i], sizes[i], sizes[i]).inverse();
    const int it_jac = run_pcg([&](const Eigen::VectorXd& r, Eigen::VectorXd& z) {
      for (size_t i = 0; i < sizes.size(); ++i)
        z.segment(pos[i], sizes[i]) = diag_inv[i] * r.segment(pos[i], sizes[i]);
    });
    Require(it_bcj * 3 <= it_jac,
            "Bordered Cluster-Jacobi must cut PCG iterations >= 3x vs block Jacobi (bcj=" +
                std::to_string(it_bcj) + ", jac=" + std::to_string(it_jac) + ")");
  }

  // Case 3 (Review Focus #4): Cross-cluster additive global factors force generalized spectral
  // radius rho > 1.0, exercising alpha = sqrt(0.95 / rho) < 1.0 damping while keeping M^{-1} SPD!
  {
    const int n_pose = 16, n_glob = 1;
    const int n_blocks = n_pose + n_glob;
    std::vector<int> sizes(n_blocks, 6), pos(n_blocks, 0);
    for (int i = 0; i < n_blocks; ++i)
      pos[i] = i * 6;
    const int N = n_blocks * 6;
    Eigen::MatrixXd S = 0.05 * Eigen::MatrixXd::Identity(N, N);
    // Two disjoint dense clusters {0..7} and {8..15} coupled weakly within each cluster, plus
    // strong additive cross-cluster+global factors (x_i + x_{i+8} + g) so dropping cross-cluster
    // off-diagonals in M_PP makes S_PG^T M_PP^{-1} S_PG ~= 2 * S_GG (rho > 1.5)!
    const int gpos = n_pose * 6;
    for (int i = 0; i < 8; ++i) {
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, N);
      J.block(0, pos[i], 6, 6) = 4.0 * Eigen::MatrixXd::Identity(6, 6);
      J.block(0, pos[i + 8], 6, 6) = 4.0 * Eigen::MatrixXd::Identity(6, 6);
      J.block(0, gpos, 6, 6) = 4.0 * Eigen::MatrixXd::Identity(6, 6);
      S += J.transpose() * J;
    }
    // Strong intra-cluster chain so {0..7} and {8..15} cluster cleanly at max_cluster_dim = 48.
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 7; ++i) {
        const int a = c * 8 + i, b = a + 1;
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, N);
        J.block(0, pos[a], 6, 6) = 10.0 * Eigen::MatrixXd::Identity(6, 6);
        J.block(0, pos[b], 6, 6) = -10.0 * Eigen::MatrixXd::Identity(6, 6);
        S += J.transpose() * J;
      }
    }
    std::vector<BlockEntry> entries;
    for (int rb = 0; rb < n_blocks; ++rb) {
      for (int cb = rb; cb < n_blocks; ++cb) {
        const Eigen::MatrixXd blk = S.block(pos[rb], pos[cb], 6, 6);
        if (rb == cb || blk.norm() > 1e-12)
          entries.push_back({rb, cb, blk});
      }
    }
    BorderedClusterJacobiCore pc;
    pc.BuildStructure(sizes, pos, entries, 48);
    Require(pc.GlobalDim() == 6, "Case 3 must detect 6-dim global block");
    pc.UpdateValues(entries, 2);
    Require(pc.LastRho() > 0.95,
            "Case 3 must genuinely trigger rho > 0.95, got rho=" + std::to_string(pc.LastRho()));
    Require(pc.LastAlpha() > 0.0 && pc.LastAlpha() < 1.0,
            "Case 3 must engage spectral damping alpha < 1.0, got alpha=" +
                std::to_string(pc.LastAlpha()));
    check_precond_spd(pc, N);
  }

  // Case 4 (Review Important #2): Slightly indefinite and rank-deficient cluster/global blocks
  // must still yield a strictly finite, strictly SPD preconditioner via eigenvalue clamping.
  {
    const int n_pose = 8, n_glob = 1;
    const int n_blocks = n_pose + n_glob;
    std::vector<int> sizes(n_blocks, 6), pos(n_blocks, 0);
    for (int i = 0; i < n_blocks; ++i)
      pos[i] = i * 6;
    const int N = n_blocks * 6;
    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(N, N);
    for (int i = 0; i < n_blocks; ++i) {
      Eigen::MatrixXd blk = Eigen::MatrixXd::Identity(6, 6);
      // Inject a negative eigenvalue (-0.05) and a zero eigenvalue on pose & global blocks.
      blk(0, 0) = -0.05;
      blk(1, 1) = 0.0;
      S.block(pos[i], pos[i], 6, 6) = blk;
    }
    const int gpos = n_pose * 6;
    for (int i = 0; i < n_pose; ++i) {
      const Eigen::MatrixXd c = 0.2 * Eigen::MatrixXd::Identity(6, 6);
      S.block(pos[i], gpos, 6, 6) = c;
      S.block(gpos, pos[i], 6, 6) = c.transpose();
    }
    std::vector<BlockEntry> entries;
    for (int rb = 0; rb < n_blocks; ++rb) {
      for (int cb = rb; cb < n_blocks; ++cb) {
        const Eigen::MatrixXd blk = S.block(pos[rb], pos[cb], 6, 6);
        if (rb == cb || blk.norm() > 1e-12)
          entries.push_back({rb, cb, blk});
      }
    }
    BorderedClusterJacobiCore pc;
    pc.BuildStructure(sizes, pos, entries, 24);
    pc.UpdateValues(entries, 2);
    for (double v : pc.CsrValues())
      Require(std::isfinite(v), "Case 4 BCJ CSR value must be finite");
    for (double v : pc.BorderFactorV())
      Require(std::isfinite(v), "Case 4 BCJ border factor V must be finite");
    check_precond_spd(pc, N);
  }
}

void TestGlobalRotationAveragingLoopOutliersImuAndRig() {
  constexpr int kFrames = 60;
  std::mt19937 rng(20261224);
  std::normal_distribution<double> noise_rad(0.0, 0.08 * Pi / 180.0);

  auto make_gt_loop = [&](bool stereo, bool async_rig,
                          Scene& scene,
                          std::vector<Eigen::Matrix3d>& gt_R,
                          std::vector<Eigen::Quaterniond>& gt_body,
                          Eigen::Matrix3d& gt_R_ext,
                          std::array<Eigen::Matrix3d, 2>& gt_bore,
                          std::vector<RigFrame>& rig_frames) {
    const int n_imgs = stereo ? (2 * kFrames) : kFrames;
    scene = Scene{};
    scene.images.resize(size_t(n_imgs));
    gt_R.resize(size_t(n_imgs));
    gt_body.resize(size_t(n_imgs));
    gt_bore[0] =
        (Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitZ()))
            .toRotationMatrix();
    gt_bore[1] =
        (Eigen::AngleAxisd(-0.5, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(2.35, Eigen::Vector3d::UnitZ()))
            .toRotationMatrix();
    gt_R_ext = gt_bore[1] * gt_bore[0].transpose();
    rig_frames.clear();

    auto body_at = [kFrames](double t) -> Eigen::Quaterniond {
      const double yaw = 2.0 * Pi * (t / double(kFrames));
      const double pitch = 0.08 * std::sin(3.0 * yaw);
      const double roll = 0.06 * std::cos(2.0 * yaw);
      return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
              Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
              Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
          .normalized();
    };

    for (int f = 0; f < kFrames; ++f) {
      const double t_l = double(f);
      const double t_r = async_rig ? (double(f) + 0.04) : double(f);
      const uint32_t id_l = uint32_t(stereo ? (2 * f) : f);
      scene.images[id_l].id = id_l;
      scene.images[id_l].camera = 0;
      scene.images[id_l].frame = f;
      scene.images[id_l].seconds = t_l;
      scene.images[id_l].pose_seconds = t_l;
      gt_body[id_l] = body_at(t_l);
      gt_R[id_l] = gt_bore[0] * gt_body[id_l].toRotationMatrix().transpose();
      if (stereo) {
        const uint32_t id_r = uint32_t(2 * f + 1);
        scene.images[id_r].id = id_r;
        scene.images[id_r].camera = 1;
        scene.images[id_r].frame = f;
        scene.images[id_r].seconds = t_r;
        scene.images[id_r].pose_seconds = t_r;
        gt_body[id_r] = body_at(t_r);
        gt_R[id_r] = gt_bore[1] * gt_body[id_r].toRotationMatrix().transpose();
        RigFrame rf;
        rf.left = id_l;
        rf.right = id_r;
        rf.dt_seconds = t_l - t_r;
        rf.synchronous = !async_rig;
        if (async_rig)
          rf.delta_rotation = (gt_body[id_l] * gt_body[id_r].conjugate()).normalized();
        rig_frames.push_back(rf);
      }
    }
  };

  auto make_pair = [&](uint32_t a, uint32_t b, const Eigen::Matrix3d& R_ba, size_t n_inliers) {
    Pair p;
    p.a = a;
    p.b = b;
    p.relative.Set(Eigen::Quaterniond(R_ba).normalized(), Eigen::Vector3d(1, 0, 0));
    p.inliers.resize(n_inliers);
    p.angle = 5.0;
    return p;
  };

  auto perturb_R = [&](const Eigen::Matrix3d& R) {
    const Eigen::Vector3d w(noise_rad(rng), noise_rad(rng), noise_rad(rng));
    return RodriguesMatrix(w) * R;
  };

  auto max_gauge_invariant_rot_err_deg = [](const std::vector<Eigen::Matrix3d>& est,
                                          const std::vector<Eigen::Matrix3d>& gt) {
    // Find best global right-rotation R_align minimizing sum ||est[i] * R_align^T - gt[i]||_F^2.
    Eigen::Matrix4d sum = Eigen::Matrix4d::Zero();
    for (size_t i = 0; i < est.size(); ++i) {
      const Eigen::Quaterniond q(gt[i].transpose() * est[i]);
      sum += q.coeffs() * q.coeffs().transpose();
    }
    const Eigen::Vector4d eig =
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(sum).eigenvectors().col(3);
    const Eigen::Matrix3d R_align =
        Eigen::Quaterniond(eig[3], eig[0], eig[1], eig[2]).normalized().toRotationMatrix();
    double max_err = 0.0;
    for (size_t i = 0; i < est.size(); ++i)
      max_err = std::max(max_err, RotationAngleDeg(est[i] * R_align.transpose() * gt[i].transpose()));
    return max_err;
  };

  // Regime 1: Pure visual 60-camera loop + 20% gross 60..150 deg outlier pairs (some high inlier).
  {
    Scene scene;
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Quaterniond> gt_body;
    Eigen::Matrix3d gt_R_ext;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    std::vector<RigFrame> rig_frames;
    make_gt_loop(false, false, scene, gt_R, gt_body, gt_R_ext, gt_bore, rig_frames);

    std::vector<Pair> pairs;
    std::vector<uint8_t> is_outlier;
    // Dense true loop edges: stride 1, 2, 3 (180 true pairs -> strong consistent triangles).
    for (int f = 0; f < kFrames; ++f) {
      for (int stride : {1, 2, 3}) {
        const uint32_t a = uint32_t(f);
        const uint32_t b = uint32_t((f + stride) % kFrames);
        const Eigen::Matrix3d R_ba = perturb_R(gt_R[b] * gt_R[a].transpose());
        pairs.push_back(make_pair(a, b, R_ba, 120));
        is_outlier.push_back(0);
      }
    }
    // Inject 45 gross outlier pairs (20% of total 225), spanning 60..150 deg error!
    std::uniform_real_distribution<double> out_deg(60.0, 150.0);
    std::normal_distribution<double> unit_d(0.0, 1.0);
    for (int k = 0; k < 45; ++k) {
      const uint32_t a = uint32_t((k * 7) % kFrames);
      const uint32_t b = uint32_t((a + 10 + (k % 20)) % kFrames);
      Eigen::Vector3d axis(unit_d(rng), unit_d(rng), unit_d(rng));
      axis.normalize();
      const Eigen::Matrix3d R_err =
          Eigen::AngleAxisd(out_deg(rng) * Pi / 180.0, axis).toRotationMatrix();
      const Eigen::Matrix3d R_ba = R_err * gt_R[b] * gt_R[a].transpose();
      pairs.push_back(make_pair(a, b, R_ba, (k % 5 == 0) ? 200 : 50));
      is_outlier.push_back(1);
    }

    ImuPriorContext imu;
    const auto res = SolveGlobalRotations(scene, pairs, imu, {});
    Require(!res.in_enh_rot_frame, "Pure visual must have in_enh_rot_frame == false");
    for (int i = 0; i < kFrames; ++i)
      Require(res.in_component[size_t(i)] != 0, "All 60 loop frames must be in main component");
    const double max_err = max_gauge_invariant_rot_err_deg(res.rotations, gt_R);
    Require(max_err < 0.5, "Pure visual max rotation err must be < 0.5 deg, got " +
                               std::to_string(max_err));
    Require(res.clean_pair_mask.size() == pairs.size(), "clean_pair_mask size mismatch");
    for (size_t i = 0; i < pairs.size(); ++i) {
      if (is_outlier[i])
        Require(res.clean_pair_mask[i] == 0, "100% of gross outlier pairs must be pruned");
      else
        Require(res.clean_pair_mask[i] == 1, "100% of clean pairs must be retained");
    }
  }

  // Regime 2: Dual-lens verified IMU + async rig with sh_LR == 0 on frames 20..30 and broken R
  // visual chain inside frames 22..28 so only IMU+Rig bridges that block cleanly in ENH frame.
  {
    Scene scene;
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Quaterniond> gt_body;
    Eigen::Matrix3d gt_R_ext;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    std::vector<RigFrame> rig_frames;
    make_gt_loop(true, true, scene, gt_R, gt_body, gt_R_ext, gt_bore, rig_frames);

    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation = gt_body;
    imu.boresight = gt_bore;
    imu.verified = {true, true};

    std::vector<Pair> pairs;
    for (int f = 0; f < kFrames; ++f) {
      const int fn = (f + 1) % kFrames;
      const uint32_t l0 = uint32_t(2 * f), l1 = uint32_t(2 * fn);
      const uint32_t r0 = uint32_t(2 * f + 1), r1 = uint32_t(2 * fn + 1);
      pairs.push_back(make_pair(l0, l1, perturb_R(gt_R[l1] * gt_R[l0].transpose()), 100));
      if (f != 22 && f != 28)  // sever R visual chain around frames 23..28
        pairs.push_back(make_pair(r0, r1, perturb_R(gt_R[r1] * gt_R[r0].transpose()), 100));
      if (f < 20 || f > 30)  // zero L-R covisibility on stationary block 20..30
        pairs.push_back(make_pair(l0, r0, perturb_R(gt_R[r0] * gt_R[l0].transpose()), 60));
    }

    const auto res = SolveGlobalRotations(scene, pairs, imu, rig_frames);
    Require(res.in_enh_rot_frame, "Dual-lens verified IMU must output in ENH frame");
    double max_err = 0.0;
    for (size_t i = 0; i < gt_R.size(); ++i) {
      Require(res.in_component[i] != 0, "All 120 stereo images must be connected in Regime 2");
      max_err = std::max(max_err, RotationAngleDeg(res.rotations[i] * gt_R[i].transpose()));
    }
    Require(max_err < 0.5, "Regime 2 ENH rotation error must be < 0.5 deg, got " +
                               std::to_string(max_err));
  }

  // Regime 3: Single-lens verified IMU ({true, false}) + sync rig -> root in verified lens 0,
  // in_enh_rot_frame == true, both lenses accurate < 0.5 deg directly in ENH frame.
  {
    Scene scene;
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Quaterniond> gt_body;
    Eigen::Matrix3d gt_R_ext;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    std::vector<RigFrame> rig_frames;
    make_gt_loop(true, false, scene, gt_R, gt_body, gt_R_ext, gt_bore, rig_frames);

    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation = gt_body;
    imu.boresight = gt_bore;
    imu.verified = {true, false};

    std::vector<Pair> pairs;
    for (int f = 0; f < kFrames; ++f) {
      const int fn = (f + 1) % kFrames;
      const uint32_t l0 = uint32_t(2 * f), l1 = uint32_t(2 * fn);
      const uint32_t r0 = uint32_t(2 * f + 1), r1 = uint32_t(2 * fn + 1);
      pairs.push_back(make_pair(l0, l1, perturb_R(gt_R[l1] * gt_R[l0].transpose()), 100));
      if (f != 22 && f != 28)
        pairs.push_back(make_pair(r0, r1, perturb_R(gt_R[r1] * gt_R[r0].transpose()), 100));
      if (f < 20 || f > 30)
        pairs.push_back(make_pair(l0, r0, perturb_R(gt_R[r0] * gt_R[l0].transpose()), 60));
    }

    const auto res = SolveGlobalRotations(scene, pairs, imu, rig_frames);
    Require(res.in_enh_rot_frame, "Single-lens verified IMU must anchor ENH frame");
    Require(scene.images[res.root_image].camera == 0, "Root must be picked from verified lens 0");
    Require(res.rig_rotation.has_value(), "Regime 3 must estimate visual rig_rotation");
    double max_err = 0.0;
    for (size_t i = 0; i < gt_R.size(); ++i) {
      Require(res.in_component[i] != 0, "All 120 images must connect via 2-pass sync Rig");
      max_err = std::max(max_err, RotationAngleDeg(res.rotations[i] * gt_R[i].transpose()));
    }
    Require(max_err < 0.5, "Regime 3 ENH rotation error must be < 0.5 deg, got " +
                               std::to_string(max_err));
  }

  // Regime 4: Sync rig without IMU -> 2-pass visual rig_rotation bridges isolated R block 23..28.
  {
    Scene scene;
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Quaterniond> gt_body;
    Eigen::Matrix3d gt_R_ext;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    std::vector<RigFrame> rig_frames;
    make_gt_loop(true, false, scene, gt_R, gt_body, gt_R_ext, gt_bore, rig_frames);

    ImuPriorContext imu;  // unavailable
    std::vector<Pair> pairs;
    for (int f = 0; f < kFrames; ++f) {
      const int fn = (f + 1) % kFrames;
      const uint32_t l0 = uint32_t(2 * f), l1 = uint32_t(2 * fn);
      const uint32_t r0 = uint32_t(2 * f + 1), r1 = uint32_t(2 * fn + 1);
      pairs.push_back(make_pair(l0, l1, perturb_R(gt_R[l1] * gt_R[l0].transpose()), 100));
      if (f != 22 && f != 28)
        pairs.push_back(make_pair(r0, r1, perturb_R(gt_R[r1] * gt_R[r0].transpose()), 100));
      if (f < 20 || f > 30)
        pairs.push_back(make_pair(l0, r0, perturb_R(gt_R[r0] * gt_R[l0].transpose()), 60));
    }

    const auto res = SolveGlobalRotations(scene, pairs, imu, rig_frames);
    Require(!res.in_enh_rot_frame, "No-IMU sync rig must have in_enh_rot_frame == false");
    Require(res.rig_rotation.has_value(), "No-IMU sync rig must recover rig_rotation in 2-pass");
    for (size_t i = 0; i < gt_R.size(); ++i)
      Require(res.in_component[i] != 0, "All 120 images must connect in Regime 4 via 2-pass Rig");
    const double max_err = max_gauge_invariant_rot_err_deg(res.rotations, gt_R);
    Require(max_err < 0.5, "Regime 4 relative rotation error must be < 0.5 deg, got " +
                               std::to_string(max_err));
  }
}

void TestGlobalPositioningAllSevenRegimes() {
  Camera cam0;
  cam0.width = 1600;
  cam0.height = 1600;
  cam0.params = {520.0, 520.0, 800.0, 800.0, 0.0, 0.0, 0.0, 0.0};
  Camera cam1 = cam0;

  // Build synthetic Reconstruction (pixels), clean Pairs, and Tracks from GT poses and 3D landmarks.
  auto build_scene_and_tracks =
      [&](const std::vector<Eigen::Matrix3d>& gt_R, const std::vector<Eigen::Vector3d>& gt_C,
          const std::vector<uint32_t>& cams, const std::vector<int>& frames,
          const std::vector<double>& times, const std::vector<Eigen::Vector3d>& pts3d,
          const std::vector<std::pair<uint32_t, uint32_t>>& pair_edges, double pixel_noise_std,
          Scene& scene, Reconstruction& model, std::vector<Pair>& pairs, Tracks& graph) {
        const size_t n_imgs = gt_R.size();
        scene = Scene{};
        scene.images.resize(n_imgs);
        model = Reconstruction{};
        model.cameras = {cam0, cam1};
        model.images.resize(n_imgs);
        std::mt19937 rng(777888);
        std::normal_distribution<double> pix_noise(0.0, pixel_noise_std);

        // Project every 3D point into visible cameras (z > 0.3 m, inside circle r < 720 px).
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> pt_obs(pts3d.size());
        for (size_t i = 0; i < n_imgs; ++i) {
          scene.images[i].id = uint32_t(i);
          scene.images[i].camera = cams[i];
          scene.images[i].frame = frames[i];
          scene.images[i].seconds = times[i];
          scene.images[i].pose_seconds = times[i];
          model.images[i].camera = cams[i];
          const Camera& c = model.cameras[cams[i]];
          for (size_t k = 0; k < pts3d.size(); ++k) {
            const Eigen::Vector3d v = gt_R[i] * (pts3d[k] - gt_C[i]);
            if (v.z() <= 0.35 || v.norm() > 60.0)
              continue;
            const Eigen::Vector2d px = c.Project(v) + Eigen::Vector2d(pix_noise(rng), pix_noise(rng));
            if ((px - Eigen::Vector2d(800.0, 800.0)).norm() > 720.0)
              continue;
            const uint32_t fidx = uint32_t(model.images[i].pixels.size());
            model.images[i].pixels.push_back(px);
            model.images[i].points.push_back(NoPoint);
            pt_obs[k].emplace_back(uint32_t(i), fidx);
          }
        }
        // Lookup map (pt, img) -> feat
        std::vector<std::unordered_map<uint32_t, uint32_t>> img_pt_feat(n_imgs);
        for (size_t k = 0; k < pts3d.size(); ++k)
          for (const auto& [im, fi] : pt_obs[k])
            img_pt_feat[im][uint32_t(k)] = fi;

        pairs.clear();
        for (const auto& [a, b] : pair_edges) {
          Pair p;
          p.a = a;
          p.b = b;
          const Eigen::Matrix3d R_ba = gt_R[b] * gt_R[a].transpose();
          const Eigen::Vector3d t_raw = gt_R[b] * (gt_C[a] - gt_C[b]);
          const Eigen::Vector3d t_unit =
              t_raw.norm() > 1e-9 ? t_raw.normalized() : Eigen::Vector3d(1, 0, 0);
          p.relative.Set(Eigen::Quaterniond(R_ba).normalized(), t_unit);
          std::vector<double> angles;
          for (const auto& [pt_id, fa] : img_pt_feat[a]) {
            const auto it = img_pt_feat[b].find(pt_id);
            if (it == img_pt_feat[b].end())
              continue;
            p.inliers.push_back({fa, it->second});
            const Eigen::Vector3d ua = (pts3d[pt_id] - gt_C[a]).normalized();
            const Eigen::Vector3d ub = (pts3d[pt_id] - gt_C[b]).normalized();
            angles.push_back(std::acos(std::clamp(ua.dot(ub), -1.0, 1.0)) * 180.0 / Pi);
          }
          if (p.inliers.size() >= 15) {
            p.angle = angles.empty() ? 0.0 : Quantile(angles, 0.5);
            pairs.push_back(std::move(p));
          }
        }
        graph = Tracks(model, pairs);
      };

  auto make_rot_result = [&](const std::vector<Eigen::Matrix3d>& R_in, uint32_t root,
                             bool in_enh, const std::optional<Eigen::Matrix3d>& R_ext) {
    GlobalRotationResult r;
    r.rotations = R_in;
    r.in_component.assign(R_in.size(), 1);
    r.root_image = root;
    r.in_enh_rot_frame = in_enh;
    r.rig_rotation = R_ext;
    return r;
  };

  // Regime 1: Straight collinear walking corridor (30 frames, NO nav) -> zero collinearity degeneracy.
  {
    constexpr int kN = 30;
    std::vector<Eigen::Matrix3d> gt_R(kN);
    std::vector<Eigen::Vector3d> gt_C(kN);
    std::vector<uint32_t> cams(kN, 0);
    std::vector<int> frames(kN);
    std::vector<double> times(kN);
    // Camera looks along +X (z_cam = +X, x_cam = -Y, y_cam = -Z) with non-uniform step spacing!
    Eigen::Matrix3d R_fwd;
    R_fwd << 0, -1, 0, 0, 0, -1, 1, 0, 0;
    double x = 0.0;
    for (int i = 0; i < kN; ++i) {
      gt_R[size_t(i)] = R_fwd;
      gt_C[size_t(i)] = Eigen::Vector3d(x, 0.0, 0.0);
      x += (i % 3 == 0) ? 0.45 : ((i % 3 == 1) ? 0.85 : 0.60);
      frames[size_t(i)] = i;
      times[size_t(i)] = double(i) * 0.5;
    }
    std::mt19937 rng(101);
    std::uniform_real_distribution<double> ux(-1.0, x + 5.0), uy(-6.0, 6.0), uz(-2.5, 4.0);
    std::vector<Eigen::Vector3d> pts;
    for (int k = 0; k < 500; ++k) {
      Eigen::Vector3d p(ux(rng), uy(rng), uz(rng));
      if (std::abs(p.y()) < 1.2 && std::abs(p.z()) < 1.0)
        p.y() += (p.y() >= 0 ? 2.0 : -2.0);
      pts.push_back(p);
    }
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    for (int i = 0; i < kN; ++i)
      for (int s : {1, 2, 3})
        if (i + s < kN)
          edges.emplace_back(uint32_t(i), uint32_t(i + s));
    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, edges, 0.15, scene, model, pairs,
                           graph);
    auto rot = make_rot_result(gt_R, 0, false, std::nullopt);
    ImuPriorContext imu;
    const auto pos = SolveGlobalPositions(scene, model, pairs, graph, {}, imu, {}, rot, 4);
    Require(!pos.aligned_to_nav, "Pure visual corridor must not set aligned_to_nav");
    // Fit 1D similarity (scale + shift) along corridor to check relative spacing accuracy < 2%.
    const double gt_len = (gt_C.back() - gt_C.front()).norm();
    const double est_len = (pos.centers.back() - pos.centers.front()).norm();
    Require(est_len > 1e-3, "Corridor must not collapse to zero length");
    const double scale = gt_len / est_len;
    const Eigen::Vector3d shift = gt_C.front() - scale * pos.centers.front();
    double max_err = 0.0;
    for (int i = 0; i < kN; ++i) {
      Require(pos.valid[size_t(i)] != 0, "All corridor cameras must be valid");
      max_err = std::max(max_err, (scale * pos.centers[size_t(i)] + shift - gt_C[size_t(i)]).norm());
    }
    Require(max_err < 0.02 * gt_len,
            "Regime 1 straight corridor spacing error must be < 2% of length, got " +
                std::to_string(max_err) + " m (len=" + std::to_string(gt_len) + ")");
  }

  // Helper to construct a 40-frame stereo closed loop (80 images) for Regimes 2, 3, 4, 5, 6, 7.
  auto make_stereo_loop_data = [&](bool stationary_block, bool pure_rot_turn,
                                   std::vector<Eigen::Matrix3d>& gt_R,
                                   std::vector<Eigen::Vector3d>& gt_C,
                                   std::vector<Eigen::Quaterniond>& gt_body,
                                   std::vector<uint32_t>& cams, std::vector<int>& frames,
                                   std::vector<double>& times, std::vector<Eigen::Vector3d>& pts,
                                   std::vector<RigFrame>& rig_frames,
                                   std::array<Eigen::Matrix3d, 2>& gt_bore,
                                   Eigen::Vector3d& gt_t_ext) {
    constexpr int kF = 40;
    const double radius = 8.0;
    gt_bore[0] = (Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX()) *
                  Eigen::AngleAxisd(-0.4, Eigen::Vector3d::UnitZ()))
                     .toRotationMatrix();
    gt_bore[1] = (Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitX()) *
                  Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()))
                     .toRotationMatrix();
    const Eigen::Vector3d lev_l(0.0, 0.06, 0.0);
    const Eigen::Vector3d lev_r(0.0, -0.06, 0.0);
    gt_t_ext = gt_bore[1] * (lev_l - lev_r);  // R_r * (C_l - C_r)

    gt_R.resize(size_t(2 * kF));
    gt_C.resize(size_t(2 * kF));
    gt_body.resize(size_t(2 * kF));
    cams.resize(size_t(2 * kF));
    frames.resize(size_t(2 * kF));
    times.resize(size_t(2 * kF));
    rig_frames.clear();

    for (int f = 0; f < kF; ++f) {
      double s = double(f) / double(kF);
      double yaw = 2.0 * Pi * s;
      Eigen::Vector3d pb(radius * std::cos(yaw), radius * std::sin(yaw), 0.15 * std::sin(2.0 * yaw));
      if (stationary_block && f >= 14 && f <= 25) {
        // Hold completely stationary at frame 14 position (12 frames) with tiny orientation wobble.
        const double yaw0 = 2.0 * Pi * (14.0 / double(kF));
        pb = Eigen::Vector3d(radius * std::cos(yaw0), radius * std::sin(yaw0),
                             0.15 * std::sin(2.0 * yaw0));
        yaw = yaw0 + 0.01 * std::sin(double(f - 14));
      } else if (pure_rot_turn && f >= 15 && f <= 20) {
        // Pure-rotation indoor turn (< 5 mm step, 45 deg yaw sweep across 6 frames).
        const double yaw0 = 2.0 * Pi * (15.0 / double(kF));
        pb = Eigen::Vector3d(radius * std::cos(yaw0), radius * std::sin(yaw0), 0.0) +
             Eigen::Vector3d(0.002 * double(f - 15), 0.0, 0.0);
        yaw = yaw0 + (45.0 * Pi / 180.0) * (double(f - 15) / 5.0);
      }
      // Body +Z forward/outward so fisheye sees surrounding cylinder landmarks cleanly.
      const Eigen::Quaterniond qb =
          (Eigen::AngleAxisd(yaw + 0.5 * Pi, Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(0.5 * Pi, Eigen::Vector3d::UnitX()) *
           Eigen::AngleAxisd(0.05 * std::sin(3.0 * yaw), Eigen::Vector3d::UnitY()))
              .normalized();
      const uint32_t il = uint32_t(2 * f), ir = uint32_t(2 * f + 1);
      gt_body[il] = qb;
      gt_body[ir] = qb;
      gt_R[il] = gt_bore[0] * qb.toRotationMatrix().transpose();
      gt_R[ir] = gt_bore[1] * qb.toRotationMatrix().transpose();
      gt_C[il] = pb + qb * lev_l;
      gt_C[ir] = pb + qb * lev_r;
      cams[il] = 0;
      cams[ir] = 1;
      frames[il] = f;
      frames[ir] = f;
      times[il] = double(f) * 0.5;
      times[ir] = double(f) * 0.5;
      rig_frames.push_back({il, ir, 0.0, true, Eigen::Quaterniond::Identity(),
                            Eigen::Vector3d::Zero()});
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<double> uang(0.0, 2.0 * Pi), ur_in(1.5, 5.5), ur_out(10.5, 16.0),
        uz(-3.5, 4.5);
    pts.clear();
    for (int k = 0; k < 900; ++k) {
      const double a = uang(rng);
      const double rad = (k % 2 == 0) ? ur_in(rng) : ur_out(rng);
      pts.emplace_back(rad * std::cos(a), rad * std::sin(a), uz(rng));
    }
  };

  auto build_stereo_edges = [](int kF, bool drop_lr_stationary) {
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    for (int f = 0; f < kF; ++f) {
      for (int s : {1, 2}) {
        const int fn = (f + s) % kF;
        edges.emplace_back(uint32_t(2 * f), uint32_t(2 * fn));
        edges.emplace_back(uint32_t(2 * f + 1), uint32_t(2 * fn + 1));
      }
      if (!drop_lr_stationary || f < 14 || f > 25)
        edges.emplace_back(uint32_t(2 * f), uint32_t(2 * f + 1));
    }
    return edges;
  };

  // Regime 2: Stationary sh_LR == 0 block (12 frames) + Soft Rig -> centers < 2 cm, L-R < 1.5 cm.
  {
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Vector3d> gt_C;
    std::vector<Eigen::Quaterniond> gt_body;
    std::vector<uint32_t> cams;
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<Eigen::Vector3d> pts;
    std::vector<RigFrame> rig_frames;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    Eigen::Vector3d gt_t_ext;
    make_stereo_loop_data(true, false, gt_R, gt_C, gt_body, cams, frames, times, pts, rig_frames,
                          gt_bore, gt_t_ext);
    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, build_stereo_edges(40, true), 0.15,
                           scene, model, pairs, graph);
    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation = gt_body;
    imu.boresight = gt_bore;
    imu.verified = {true, true};
    auto rot = make_rot_result(gt_R, 0, true, gt_bore[1] * gt_bore[0].transpose());
    const auto pos = SolveGlobalPositions(scene, model, pairs, graph, gt_C, imu, rig_frames, rot, 4);
    Require(pos.aligned_to_nav, "Regime 2 must align to nav");
    double max_stat_err = 0.0, max_lr_err = 0.0;
    for (int f = 14; f <= 25; ++f) {
      const uint32_t il = uint32_t(2 * f), ir = uint32_t(2 * f + 1);
      max_stat_err = std::max(max_stat_err, (pos.centers[il] - gt_C[il]).norm());
      max_stat_err = std::max(max_stat_err, (pos.centers[ir] - gt_C[ir]).norm());
      const double bl_err =
          std::abs((pos.centers[il] - pos.centers[ir]).norm() - (gt_C[il] - gt_C[ir]).norm());
      max_lr_err = std::max(max_lr_err, bl_err);
    }
    Require(max_stat_err < 0.02,
            "Regime 2 stationary center error must be < 2 cm, got " + std::to_string(max_stat_err));
    Require(max_lr_err < 0.015,
            "Regime 2 stationary L-R baseline error must be < 1.5 cm, got " +
                std::to_string(max_lr_err));
  }

  // Regime 3: 2.6 m bent SLAM + verified dual-lens IMU -> recovers true closed loop (< 2 cm!).
  {
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Vector3d> gt_C;
    std::vector<Eigen::Quaterniond> gt_body;
    std::vector<uint32_t> cams;
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<Eigen::Vector3d> pts;
    std::vector<RigFrame> rig_frames;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    Eigen::Vector3d gt_t_ext;
    make_stereo_loop_data(false, false, gt_R, gt_C, gt_body, cams, frames, times, pts, rig_frames,
                          gt_bore, gt_t_ext);
    // Synthesize smooth bent SLAM: rotate incremental steps & body orientations by cumulative yaw bend
    // reaching 25 deg (~3.3 m end-to-end opening on radius 8 m loop!).
    std::vector<Eigen::Vector3d> bent_nav(gt_C.size());
    std::vector<Eigen::Quaterniond> bent_body(gt_body.size());
    for (int f = 0; f < 40; ++f) {
      const double bend_rad = (25.0 * Pi / 180.0) * (double(f) / 39.0);
      const Eigen::Quaterniond q_bend(Eigen::AngleAxisd(bend_rad, Eigen::Vector3d::UnitZ()));
      for (int c = 0; c < 2; ++c) {
        const size_t id = size_t(2 * f + c);
        bent_body[id] = (q_bend * gt_body[id]).normalized();
        if (f == 0) {
          bent_nav[id] = gt_C[id];
        } else {
          const size_t prev = size_t(2 * (f - 1) + c);
          bent_nav[id] = bent_nav[prev] + q_bend * (gt_C[id] - gt_C[prev]);
        }
      }
    }
    const double nav_gap = ((bent_nav[78] - bent_nav[0]) - (gt_C[78] - gt_C[0])).norm();
    Require(nav_gap > 2.5, "Synthetic SLAM bend must open loop by > 2.5 m, got " +
                               std::to_string(nav_gap));

    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, build_stereo_edges(40, false),
                           0.15, scene, model, pairs, graph);
    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation = bent_body;
    imu.boresight = gt_bore;
    imu.verified = {true, true};
    auto rot = make_rot_result(gt_R, 0, true, gt_bore[1] * gt_bore[0].transpose());
    const auto pos =
        SolveGlobalPositions(scene, model, pairs, graph, bent_nav, imu, rig_frames, rot, 4);
    // Check true loop-closure geometry (align recovered closed loop to GT by SE(3) rigid fit).
    Eigen::Vector3d mean_e = Eigen::Vector3d::Zero(), mean_g = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < gt_C.size(); ++i) {
      mean_e += pos.centers[i];
      mean_g += gt_C[i];
    }
    mean_e /= double(gt_C.size());
    mean_g /= double(gt_C.size());
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < gt_C.size(); ++i)
      cov += (gt_C[i] - mean_g) * (pos.centers[i] - mean_e).transpose();
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R_fit = svd.matrixU() * svd.matrixV().transpose();
    if (R_fit.determinant() < 0) {
      Eigen::Matrix3d U = svd.matrixU();
      U.col(2) = -U.col(2);
      R_fit = U * svd.matrixV().transpose();
    }
    const Eigen::Vector3d t_fit = mean_g - R_fit * mean_e;
    double max_loop_err = 0.0;
    for (size_t i = 0; i < gt_C.size(); ++i)
      max_loop_err = std::max(max_loop_err, (R_fit * pos.centers[i] + t_fit - gt_C[i]).norm());
    Require(max_loop_err < 0.02,
            "Regime 3 bent SLAM closed-loop error must be < 2 cm, got " +
                std::to_string(max_loop_err));
  }

  // Regime 4: Isolated 25 cm POS glitch at frame 20 -> reconstructed step matches GT < 2 cm.
  {
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Vector3d> gt_C;
    std::vector<Eigen::Quaterniond> gt_body;
    std::vector<uint32_t> cams;
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<Eigen::Vector3d> pts;
    std::vector<RigFrame> rig_frames;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    Eigen::Vector3d gt_t_ext;
    make_stereo_loop_data(false, false, gt_R, gt_C, gt_body, cams, frames, times, pts, rig_frames,
                          gt_bore, gt_t_ext);
    std::vector<Eigen::Vector3d> glitch_nav = gt_C;
    for (int f = 20; f < 40; ++f) {
      glitch_nav[size_t(2 * f)] += Eigen::Vector3d(0.25, 0.0, 0.0);
      glitch_nav[size_t(2 * f + 1)] += Eigen::Vector3d(0.25, 0.0, 0.0);
    }
    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, build_stereo_edges(40, false),
                           0.15, scene, model, pairs, graph);
    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation = gt_body;
    imu.boresight = gt_bore;
    imu.verified = {true, true};
    auto rot = make_rot_result(gt_R, 0, true, gt_bore[1] * gt_bore[0].transpose());
    const auto pos =
        SolveGlobalPositions(scene, model, pairs, graph, glitch_nav, imu, rig_frames, rot, 4);
    const Eigen::Vector3d est_step = pos.centers[40] - pos.centers[38];
    const Eigen::Vector3d gt_step = gt_C[40] - gt_C[38];
    const double step_err = (est_step - gt_step).norm();
    Require(step_err < 0.02, "Regime 4 step error across 25 cm POS glitch must be < 2 cm, got " +
                                 std::to_string(step_err));
  }

  // Regime 5: No-IMU metric scene (imu.verified={false,false}, nav non-empty, 110 deg arbitrary
  // Stage-1 visual-to-ENH rotation) -> Step 2a/2b strictly in Stage-1 visual frame, Step 2c SE(3)
  // aligns back to ENH within < 3 cm and < 1 deg!
  {
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Vector3d> gt_C;
    std::vector<Eigen::Quaterniond> gt_body;
    std::vector<uint32_t> cams;
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<Eigen::Vector3d> pts;
    std::vector<RigFrame> rig_frames;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    Eigen::Vector3d gt_t_ext;
    make_stereo_loop_data(false, false, gt_R, gt_C, gt_body, cams, frames, times, pts, rig_frames,
                          gt_bore, gt_t_ext);
    // Rotate Stage-1 rotations into arbitrary visual frame (110 deg offset from ENH!).
    const Eigen::Matrix3d R_vis_from_enh =
        Eigen::AngleAxisd(110.0 * Pi / 180.0, Eigen::Vector3d(0.3, -0.5, 0.8).normalized())
            .toRotationMatrix();
    std::vector<Eigen::Matrix3d> vis_R(gt_R.size());
    for (size_t i = 0; i < gt_R.size(); ++i)
      vis_R[i] = gt_R[i] * R_vis_from_enh.transpose();

    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, build_stereo_edges(40, false),
                           0.15, scene, model, pairs, graph);
    ImuPriorContext imu;  // verified = {false, false}
    auto rot = make_rot_result(vis_R, 0, false, gt_bore[1] * gt_bore[0].transpose());
    const auto pos = SolveGlobalPositions(scene, model, pairs, graph, gt_C, imu, rig_frames, rot, 4);
    Require(pos.aligned_to_nav, "Regime 5 must align visual frame to ENH nav in Step 2c");
    double max_pos_err = 0.0, max_rot_err = 0.0;
    for (size_t i = 0; i < gt_C.size(); ++i) {
      max_pos_err = std::max(max_pos_err, (pos.centers[i] - gt_C[i]).norm());
      max_rot_err = std::max(max_rot_err, RotationAngleDeg(rot.rotations[i] * gt_R[i].transpose()));
    }
    Require(max_pos_err < 0.03,
            "Regime 5 no-IMU 110-deg ENH pos err must be < 3 cm, got " +
                std::to_string(max_pos_err));
    Require(max_rot_err < 1.0,
            "Regime 5 no-IMU 110-deg ENH rot err must be < 1 deg, got " +
                std::to_string(max_rot_err));
  }

  // Regime 6: Single-lens verified IMU mixed mode ({true, false}) + sync rig -> < 3 cm in ENH.
  {
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Vector3d> gt_C;
    std::vector<Eigen::Quaterniond> gt_body;
    std::vector<uint32_t> cams;
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<Eigen::Vector3d> pts;
    std::vector<RigFrame> rig_frames;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    Eigen::Vector3d gt_t_ext;
    make_stereo_loop_data(false, false, gt_R, gt_C, gt_body, cams, frames, times, pts, rig_frames,
                          gt_bore, gt_t_ext);
    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, build_stereo_edges(40, false),
                           0.15, scene, model, pairs, graph);
    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation = gt_body;
    imu.boresight = gt_bore;
    imu.verified = {true, false};
    auto rot = make_rot_result(gt_R, 0, true, gt_bore[1] * gt_bore[0].transpose());
    const auto pos = SolveGlobalPositions(scene, model, pairs, graph, gt_C, imu, rig_frames, rot, 4);
    double max_pos_err = 0.0;
    for (size_t i = 0; i < gt_C.size(); ++i)
      max_pos_err = std::max(max_pos_err, (pos.centers[i] - gt_C[i]).norm());
    Require(max_pos_err < 0.03,
            "Regime 6 single-lens IMU mixed mode pos err must be < 3 cm, got " +
                std::to_string(max_pos_err));
  }

  // Regime 7 (Review Focus #1 & #2): Duplicate same-image observations in Tracks + pure-rotation
  // indoor turn (< 1 cm nav step, 45 deg sweep) in Path 2 (no IMU) -> zero crash/NaN & < 3 cm.
  {
    std::vector<Eigen::Matrix3d> gt_R;
    std::vector<Eigen::Vector3d> gt_C;
    std::vector<Eigen::Quaterniond> gt_body;
    std::vector<uint32_t> cams;
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<Eigen::Vector3d> pts;
    std::vector<RigFrame> rig_frames;
    std::array<Eigen::Matrix3d, 2> gt_bore;
    Eigen::Vector3d gt_t_ext;
    make_stereo_loop_data(false, true, gt_R, gt_C, gt_body, cams, frames, times, pts, rig_frames,
                          gt_bore, gt_t_ext);
    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, build_stereo_edges(40, false),
                           0.15, scene, model, pairs, graph);
    // Inject duplicate same-image observations into the first 50 tracks (Review Focus #1).
    for (size_t t = 0; t < std::min<size_t>(50, graph.tracks.size()); ++t)
      if (!graph.tracks[t].empty())
        graph.tracks[t].push_back(graph.tracks[t].front());
    const Eigen::Matrix3d R_vis =
        Eigen::AngleAxisd(75.0 * Pi / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    std::vector<Eigen::Matrix3d> vis_R(gt_R.size());
    for (size_t i = 0; i < gt_R.size(); ++i)
      vis_R[i] = gt_R[i] * R_vis.transpose();
    ImuPriorContext imu;
    auto rot = make_rot_result(vis_R, 0, false, gt_bore[1] * gt_bore[0].transpose());
    const auto pos = SolveGlobalPositions(scene, model, pairs, graph, gt_C, imu, rig_frames, rot, 4);
    double max_pos_err = 0.0;
    for (size_t i = 0; i < gt_C.size(); ++i) {
      Require(pos.centers[i].allFinite(), "Regime 7 centers must be finite");
      max_pos_err = std::max(max_pos_err, (pos.centers[i] - gt_C[i]).norm());
    }
    Require(max_pos_err < 0.03,
            "Regime 7 dup-obs + pure-rotation turn err must be < 3 cm, got " +
                std::to_string(max_pos_err));
  }

  // Regime 8 (Review Critical #3): Path 2 (has_nav == true, no verified IMU) with ALL pairwise
  // nav baselines < 5 cm (0.01 m step, max pair 0.03 m, stationary_edges > 0, m_count == 0) ->
  // must trigger Step 2a path3_visual_fallback AND Step 2b m_count==0 scale gauge, recovering
  // accurate metric positions without collapsing toward C_root = 0!
  {
    constexpr int kF = 16;
    std::vector<Eigen::Matrix3d> gt_R(kF);
    std::vector<Eigen::Vector3d> gt_C(kF);
    std::vector<uint32_t> cams(kF, 0);
    std::vector<int> frames(kF);
    std::vector<double> times(kF);
    for (int f = 0; f < kF; ++f) {
      frames[f] = f;
      times[f] = double(f) * 0.5;
      const double a = 0.12 * double(f);
      gt_C[size_t(f)] = Eigen::Vector3d(0.01 * double(f), 0.006 * std::sin(a * 3.0), 0.0);
      gt_R[size_t(f)] =
          Eigen::AngleAxisd(0.02 * double(f), Eigen::Vector3d::UnitZ()).toRotationMatrix();
    }
    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> ux(-0.2, 0.35), uy(-0.25, 0.25), uz(0.3, 0.8);
    std::vector<Eigen::Vector3d> pts(220);
    for (auto& p : pts)
      p = Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    for (int i = 0; i < kF; ++i)
      for (int j = i + 1; j < kF && j <= i + 3; ++j)
        edges.emplace_back(uint32_t(i), uint32_t(j));
    Scene scene;
    Reconstruction model;
    std::vector<Pair> pairs;
    Tracks graph(model, pairs);
    build_scene_and_tracks(gt_R, gt_C, cams, frames, times, pts, edges, 0.05, scene, model, pairs,
                           graph);
    const Eigen::Matrix3d R_vis =
        Eigen::AngleAxisd(55.0 * Pi / 180.0, Eigen::Vector3d(0.2, 0.7, 0.6).normalized())
            .toRotationMatrix();
    std::vector<Eigen::Matrix3d> vis_R(kF);
    for (int i = 0; i < kF; ++i)
      vis_R[size_t(i)] = gt_R[size_t(i)] * R_vis.transpose();
    ImuPriorContext imu;  // verified = {false, false}
    auto rot = make_rot_result(vis_R, 0, false, std::nullopt);
    const auto pos =
        SolveGlobalPositions(scene, model, pairs, graph, gt_C, imu, {}, rot, 4);
    Require(pos.report.at("init_path").get<std::string>() == "path3_visual_fallback",
            "Regime 8 low-step Path 2 must trigger path3_visual_fallback, got " +
                pos.report.dump());
    Require(pos.aligned_to_nav, "Regime 8 must align recovered visual constellation to ENH nav");
    double max_pos_err = 0.0;
    for (int i = 0; i < kF; ++i) {
      Require(pos.centers[size_t(i)].allFinite(), "Regime 8 centers must be finite");
      max_pos_err = std::max(max_pos_err, (pos.centers[size_t(i)] - gt_C[size_t(i)]).norm());
    }
    Require(max_pos_err < 0.01,
            "Regime 8 low-step Path 2 pos err must be < 1 cm, got " +
                std::to_string(max_pos_err));
  }
}

void TestGlobalSfmEndToEndSyncAndAsyncRig() {
  // Build a complete synthetic stereo loop on disk (features, matches.bin, pairs.json, pos/enh)
  // and run full Reconstruct(...) for:
  //   (a) Async dual-fisheye with verified IMU + sh_LR == 0 stationary block
  //   (b) Sync dual-fisheye without IMU
  //   (c) Review Focus #5: 2 disconnected images (RegistrationIncomplete vs allow_partial=true)
  auto run_synthetic_reconstruct = [](const std::string& tag, bool async_rig, bool with_imu,
                                      bool add_disconnected) {
    TempDirGuard tmp("global_sfm_" + tag);
    fs::create_directories(tmp.path / "cache/features");

    const Camera cam0 = MakeFisheyeCamera(0);
    const Camera cam1 = MakeFisheyeCamera(1);
    constexpr int kF = 36;
    const int extra = add_disconnected ? 2 : 0;
    const int n_imgs = 2 * kF + extra;
    const double radius = 8.0;

    const Eigen::Matrix3d bore0 =
        (Eigen::AngleAxisd(0.20, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(-0.35, Eigen::Vector3d::UnitZ()))
            .toRotationMatrix();
    const Eigen::Matrix3d bore1 =
        (Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()))
            .toRotationMatrix();
    const Eigen::Vector3d lev_l(0.0, 0.06, 0.0), lev_r(0.0, -0.06, 0.0);

    // 3D body motion with non-planar pitch/roll excitation so hand-eye calibrates cleanly.
    auto body_pose_at = [&](double t, Eigen::Vector3d& pos, Eigen::Quaterniond& q_b2e,
                            double& pitch_deg, double& roll_deg, double& yaw_deg) {
      const double u = t / (double(kF) * 0.5);
      const double yaw_rad = 2.0 * Pi * u;
      double p_u = u;
      if (async_rig && t >= 6.0 && t <= 8.5)
        p_u = 6.0 / (double(kF) * 0.5);
      const double p_yaw = 2.0 * Pi * p_u;
      pos = Eigen::Vector3d(radius * std::cos(p_yaw), radius * std::sin(p_yaw),
                            0.25 * std::sin(2.0 * p_yaw));
      const double rx_deg = 12.0 * std::sin(3.0 * yaw_rad);
      const double ry_deg = 10.0 * std::cos(2.0 * yaw_rad);
      const double rz_deg = (yaw_rad + 0.5 * Pi) * 180.0 / Pi;
      pitch_deg = rx_deg;
      roll_deg = ry_deg;
      yaw_deg = rz_deg;
      const Eigen::Matrix3d rot =
          (Eigen::AngleAxisd(rz_deg * Pi / 180.0, Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(rx_deg * Pi / 180.0, Eigen::Vector3d::UnitX()) *
           Eigen::AngleAxisd(ry_deg * Pi / 180.0, Eigen::Vector3d::UnitY()))
              .toRotationMatrix();
      q_b2e = Eigen::Quaterniond(rot).normalized();
    };

    const fs::path pos_path = tmp.path / "pos.txt";
    const fs::path enh_path = tmp.path / "pos_enh.txt";
    Eigen::Vector3d enh_origin = Eigen::Vector3d::Zero();
    {
      std::ofstream fp(pos_path), fe(enh_path);
      fp.precision(9);
      fe.precision(9);
      const int n_rows = int((double(kF) * 0.5 + 1.5) * 100.0);
      for (int r = 0; r <= n_rows; ++r) {
        const double t = -0.5 + 0.01 * double(r);
        Eigen::Vector3d p;
        Eigen::Quaterniond qb;
        double pd, rd, yd;
        body_pose_at(t, p, qb, pd, rd, yd);
        if (r == 0)
          enh_origin = p;
        const Eigen::Vector3d p_rel = p - enh_origin;
        fp << "2400 " << std::fixed << t << " " << p_rel.x() << " " << p_rel.y() << " "
           << p_rel.z();
        fe << "2400 " << std::fixed << t << " " << p_rel.x() << " " << p_rel.y() << " "
           << p_rel.z();
        if (with_imu) {
          fp << " 0 0 0 " << pd << " " << rd << " " << yd;
          fe << " 0 0 0 " << pd << " " << rd << " " << yd;
        }
        fp << "\n";
        fe << "\n";
      }
    }

    Scene scene;
    scene.navigation = pos_path;
    scene.enh = enh_path;
    scene.cameras = {cam0, cam1};
    scene.images.resize(size_t(n_imgs));

    std::vector<Pose> gt_poses(static_cast<size_t>(n_imgs));
    const Eigen::Matrix3d R_look_out =
        Eigen::AngleAxisd(0.5 * Pi, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const std::array<Eigen::Matrix3d, 2> bore = {bore0 * R_look_out, bore1 * R_look_out};

    for (int f = 0; f < kF; ++f) {
      const double tl = double(f) * 0.5;
      const double tr = async_rig ? (tl + 0.04) : tl;
      for (int c = 0; c < 2; ++c) {
        const uint32_t id = uint32_t(2 * f + c);
        const double t = (c == 0) ? tl : tr;
        Eigen::Vector3d p;
        Eigen::Quaterniond qb;
        double pd, rd, yd;
        body_pose_at(t, p, qb, pd, rd, yd);
        const Eigen::Vector3d p_rel = p - enh_origin;
        const Eigen::Vector3d cam_center = p_rel + qb * (c == 0 ? lev_l : lev_r);
        const Eigen::Matrix3d R_w2c = bore[size_t(c)] * qb.toRotationMatrix().transpose();
        gt_poses[id].Set(Eigen::Quaterniond(R_w2c).normalized(), -(R_w2c * cam_center));

        scene.images[id].id = id;
        scene.images[id].camera = uint32_t(c);
        scene.images[id].name = (c == 0 ? "L/img_" : "R/img_") + std::to_string(f) + ".JPG";
        scene.images[id].frame = f;
        scene.images[id].week = 2400;
        scene.images[id].seconds = t;
        scene.images[id].pose_seconds = t;
        scene.images[id].navigation_raw = cam_center;
      }
    }
    for (int e = 0; e < extra; ++e) {
      const uint32_t id = uint32_t(2 * kF + e);
      scene.images[id].id = id;
      scene.images[id].camera = uint32_t(e % 2);
      scene.images[id].name = (e % 2 == 0 ? "L/iso_" : "R/iso_") + std::to_string(e) + ".JPG";
      scene.images[id].frame = kF + e;
      scene.images[id].week = 2400;
      scene.images[id].seconds = double(kF) * 0.5 + 0.2 * double(e + 1);
      scene.images[id].pose_seconds = scene.images[id].seconds;
      scene.images[id].navigation_raw = Eigen::Vector3d(50.0 + double(e), 50.0, 0.0);
    }

    std::mt19937 rng(314159);
    std::uniform_real_distribution<double> uang(0.0, 2.0 * Pi), ur_in(1.0, 5.8), ur_out(10.2, 16.5),
        uz(-6.0, 6.5);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(1600);
    for (int k = 0; k < 1600; ++k) {
      const double a = uang(rng);
      const double rad = (k % 2 == 0) ? ur_in(rng) : ur_out(rng);
      pts.emplace_back(rad * std::cos(a), rad * std::sin(a), uz(rng));
    }
    for (auto& p : pts)
      p -= enh_origin;

    std::normal_distribution<double> pix_n(0.0, 0.15);
    std::vector<std::unordered_map<uint32_t, uint32_t>> img_pt_feat(static_cast<size_t>(n_imgs));
    for (uint32_t id = 0; id < uint32_t(n_imgs); ++id) {
      FeatureSet fset;
      fset.image = id;
      fset.dimension = 256;
      const Camera& cam = scene.cameras[scene.images[id].camera];
      if (id < uint32_t(2 * kF)) {
        for (uint32_t k = 0; k < uint32_t(pts.size()); ++k) {
          const Eigen::Vector3d v = gt_poses[id].Apply(pts[k]);
          if (v.z() <= 0.35 || v.norm() > 40.0)
            continue;
          const Eigen::Vector2d px = cam.Project(v) + Eigen::Vector2d(pix_n(rng), pix_n(rng));
          const double r_norm = std::hypot((px.x() - cam.params[2]) / cam.params[0],
                                           (px.y() - cam.params[3]) / cam.params[1]);
          if (r_norm > cam.Radius() - 0.02)
            continue;
          const uint32_t fidx = uint32_t(fset.pixels.size());
          fset.pixels.push_back({float(px.x()), float(px.y())});
          fset.normalized.push_back({float(px.x() / cam.width), float(px.y() / cam.height)});
          fset.scores.push_back(1.0f);
          fset.colors.push_back({120, 150, 180});
          std::vector<float> desc(256, 0.0f);
          desc[k % 256] = 1.0f;
          fset.descriptors.insert(fset.descriptors.end(), desc.begin(), desc.end());
          img_pt_feat[id][k] = fidx;
        }
      } else {
        // Minimum 32 valid features so ReadFeatures passes on disconnected images.
        for (int d = 0; d < 32; ++d) {
          fset.pixels.push_back({float(400 + d * 10), float(400 + d * 5)});
          fset.normalized.push_back({0.5f, 0.5f});
          fset.scores.push_back(0.5f);
          fset.colors.push_back({80, 80, 80});
          std::vector<float> desc(256, 0.0f);
          desc[size_t(255 - (d % 16))] = 1.0f;
          fset.descriptors.insert(fset.descriptors.end(), desc.begin(), desc.end());
        }
      }
      WriteFeatures(FeaturePath(tmp.path, id), fset);
    }

    Json pairs_json = {{"pairs", Json::array()}};
    {
      MatchArchiveWriter writer(MatchesPath(tmp.path));
      auto emit_pair = [&](uint32_t a, uint32_t b) {
        if (a > b)
          std::swap(a, b);
        MatchSet ms;
        ms.a = a;
        ms.b = b;
        for (const auto& [pt_id, fa] : img_pt_feat[a]) {
          const auto it = img_pt_feat[b].find(pt_id);
          if (it != img_pt_feat[b].end())
            ms.matches.push_back({fa, it->second, 0.95f});
        }
        if (ms.matches.size() >= 24) {
          writer.Append(ms);
          pairs_json["pairs"].push_back({a, b});
        }
      };
      for (int f = 0; f < kF; ++f) {
        for (int s : {1, 2}) {
          const int fn = (f + s) % kF;
          emit_pair(uint32_t(2 * f), uint32_t(2 * fn));
          emit_pair(uint32_t(2 * f + 1), uint32_t(2 * fn + 1));
        }
        if (!async_rig || f < 12 || f > 17)
          emit_pair(uint32_t(2 * f), uint32_t(2 * f + 1));
      }
      writer.Flush();
    }
    WriteJson(tmp.path / "cache/pairs.json", pairs_json);

    Json report;
    if (add_disconnected) {
      bool threw = false;
      try {
        Reconstruct(scene, tmp.path, 4, report, false, false, 4);
      } catch (const RegistrationIncomplete& ex) {
        threw = true;
        Require(ex.images.size() == 2 && ex.images[0] == uint32_t(2 * kF) &&
                    ex.images[1] == uint32_t(2 * kF + 1),
                "RegistrationIncomplete must name exactly the 2 disconnected images");
      }
      Require(threw, "Reconstruct(allow_partial=false) must throw RegistrationIncomplete");
      Require(fs::exists(tmp.path / "cache/unregistered.json"),
              "Must write cache/unregistered.json on incomplete registration");
      const Json unreg = ReadJson(tmp.path / "cache/unregistered.json");
      Require(unreg.size() == 2 && unreg[0].get<uint32_t>() == uint32_t(2 * kF) &&
                  unreg[1].get<uint32_t>() == uint32_t(2 * kF + 1),
              "cache/unregistered.json must list exact 2 disconnected IDs");

      Json partial_report;
      const Reconstruction pm = Reconstruct(scene, tmp.path, 4, partial_report, false, true, 4);
      Require(pm.Registered() == size_t(2 * kF),
              "allow_partial=true must register the full 72-image connected component");
      Require(partial_report.at("visual_seams").at("passed").get<bool>(),
              "Partial global SfM must pass visual seam audit");
      return;
    }

    const Reconstruction m = Reconstruct(scene, tmp.path, 4, report, false, false, 4);
    Require(m.Registered() == size_t(n_imgs),
            tag + ": expected 100% registration, got " + std::to_string(m.Registered()) + "/" +
                std::to_string(n_imgs));
    Require(report.contains("global_rotation") && report.contains("global_position") &&
                report.contains("soft_rig"),
            tag + ": report must contain global_rotation, global_position, soft_rig");
    Require(!report.contains("seed") && !report.contains("jump_bridges") &&
                !report.contains("pose_graph"),
            tag + ": report must not contain retired incremental/PGO keys");
    Require(report.at("visual_seams").at("passed").get<bool>(),
            tag + ": visual_seams audit must pass with 0 severe seams");
    std::vector<double> errs;
    for (const auto& pt : m.points)
      if (!pt.track.empty())
        errs.push_back(m.PointError(pt));
    Require(!errs.empty() && Quantile(errs, 0.5) < 1.0,
            tag + ": median reprojection error must be < 1.0 px");
  };

  run_synthetic_reconstruct("async_imu_stationary", true, true, false);
  run_synthetic_reconstruct("sync_no_imu", false, false, false);
  run_synthetic_reconstruct("disconnected_guard", false, false, true);

  // Subtest 4: GlobalTriangulateTracks rejects > 4.5 px noisy views, picks the clean feature on
  // duplicate-image merged DSU tracks, and resists a single extreme-angle outlier endpoint.
  {
    Camera tcam;
    tcam.width = 1600;
    tcam.height = 1600;
    tcam.params = {520.0, 520.0, 800.0, 800.0, 0.0, 0.0, 0.0, 0.0};
    Reconstruction tm;
    tm.cameras = {tcam, tcam};
    tm.images.resize(7);
    const Eigen::Vector3d gt_pt(1.5, 0.2, 4.0);
    for (uint32_t i = 0; i < 7; ++i) {
      tm.images[i].camera = 0;
      tm.images[i].registered = true;
      const Eigen::Vector3d c(double(i) * 0.5, 0.0, 0.0);
      tm.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c);
      const Eigen::Vector2d px = tcam.Project(tm.images[i].pose.Apply(gt_pt));
      if (i == 0) {
        // Duplicate-image merged DSU track: feature 0 is a bad landmark (+40 px), feature 1 is true.
        tm.images[i].pixels = {px + Eigen::Vector2d(40.0, -35.0), px};
        tm.images[i].points = {NoPoint, NoPoint};
      } else if (i == 5) {
        // 5.5 px noisy view: must be rejected by the 4.5 px multi-view gate.
        tm.images[i].pixels = {px + Eigen::Vector2d(5.5, 0.0)};
        tm.images[i].points = {NoPoint};
      } else if (i == 6) {
        // Extreme outlier endpoint ray (+250 px) that would poison a widest-only pair selector.
        tm.images[i].pixels = {px + Eigen::Vector2d(-250.0, 180.0)};
        tm.images[i].points = {NoPoint};
      } else {
        tm.images[i].pixels = {px};
        tm.images[i].points = {NoPoint};
      }
    }
    Tracks graph(tm, {});
    graph.tracks.push_back({{0, 0}, {0, 1}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}});
    std::vector<uint64_t> pts;
    GlobalTriangulateTracks(tm, graph, pts, 2, 0.25);
    Require(pts.size() == 1 && pts[0] != NoPoint,
            "GlobalTriangulateTracks must recover clean landmark despite outlier & duplicate");
    const auto& tr = tm.points[pts[0]].track;
    Require(tr.size() == 5, "Expected 5 clean observations (images 0..4), got " +
                                std::to_string(tr.size()));
    Require(tm.images[0].points[0] == NoPoint && tm.images[0].points[1] == pts[0],
            "Must select clean feature 1 over noisy feature 0 in duplicate image");
    Require(tm.images[5].points[0] == NoPoint && tm.images[6].points[0] == NoPoint,
            "Must reject 5.5 px noisy view and extreme outlier endpoint");
    Require((tm.points[pts[0]].xyz - gt_pt).norm() < 1e-3,
            "Recovered 3D point must match ground truth within 1 mm");
  }

  // Subtest 5 (Review Critical #1): Stage 6 calibrate retryable PnP rescue failure under
  // allow_partial == false MUST throw RegistrationIncomplete instead of silently dropping the
  // image and returning a partial model.
  {
    TempDirGuard tmp("global_sfm_stage6_rescue_fail");
    fs::create_directories(tmp.path / "cache/features");
    constexpr int kF = 16;
    const int n_main = 2 * kF;
    const uint32_t bad_id = uint32_t(n_main);
    const int n_imgs = n_main + 1;

    Camera cam0, cam1;
    cam0.width = 1600;
    cam0.height = 1600;
    cam0.params = {520.0, 520.0, 800.0, 800.0, 0.02, -0.01, 0.0, 0.0};
    cam1 = cam0;
    const double radius = 3.5;

    const fs::path pos_path = tmp.path / "pos.txt";
    const fs::path enh_path = tmp.path / "pos_enh.txt";
    {
      std::ofstream fp(pos_path), fe(enh_path);
      fp.precision(9);
      fe.precision(9);
      for (int r = 0; r <= 1000; ++r) {
        const double t = -0.5 + 0.01 * double(r);
        const double yaw = 2.0 * Pi * (t / (double(kF) * 0.5));
        const Eigen::Vector3d p(radius * std::cos(yaw), radius * std::sin(yaw), 0.1 * std::sin(yaw));
        fp << "2400 " << std::fixed << t << " " << p.x() << " " << p.y() << " " << p.z() << "\n";
        fe << "2400 " << std::fixed << t << " " << p.x() << " " << p.y() << " " << p.z() << "\n";
      }
    }

    Scene scene;
    scene.navigation = pos_path;
    scene.enh = enh_path;
    scene.cameras = {cam0, cam1};
    scene.images.resize(size_t(n_imgs));
    std::vector<Pose> gt_poses(static_cast<size_t>(n_imgs));
    const Eigen::Matrix3d R_look_out =
        Eigen::AngleAxisd(0.5 * Pi, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const Eigen::Matrix3d bore0 =
        Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitZ()).toRotationMatrix() * R_look_out;
    const Eigen::Matrix3d bore1 =
        Eigen::AngleAxisd(-0.25, Eigen::Vector3d::UnitZ()).toRotationMatrix() * R_look_out;

    for (int f = 0; f < kF; ++f) {
      const double u = double(f) / double(kF);
      const double yaw = 2.0 * Pi * u;
      const Eigen::Vector3d p(radius * std::cos(yaw), radius * std::sin(yaw), 0.1 * std::sin(yaw));
      const Eigen::Matrix3d qb =
          Eigen::AngleAxisd(yaw + 0.5 * Pi, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      for (int c = 0; c < 2; ++c) {
        const uint32_t id = uint32_t(2 * f + c);
        const Eigen::Vector3d cc = p + qb * Eigen::Vector3d(c == 0 ? -0.05 : 0.05, 0.0, 0.0);
        const Eigen::Matrix3d R = (c == 0 ? bore0 : bore1) * qb.transpose();
        gt_poses[id].Set(Eigen::Quaterniond(R).normalized(), -(R * cc));
        scene.images[id].id = id;
        scene.images[id].camera = uint32_t(c);
        scene.images[id].name = (c == 0 ? "L/m_" : "R/m_") + std::to_string(f) + ".JPG";
        scene.images[id].frame = f;
        scene.images[id].week = 2400;
        scene.images[id].seconds = double(f) * 0.5;
        scene.images[id].pose_seconds = double(f) * 0.5;
        scene.images[id].navigation_raw = cc;
      }
    }
    // bad_id sits next to image 0 with clean baseline, observing ONLY 2-view points shared with
    // image 0 (48 features across >= 12 cells, zero 3-view tracks!): passes Stages 1-5 cleanly,
    // triggers CalibrationCoverageIncomplete in Stage 6, and after unregister({bad_id}) its 2-view
    // points are deleted so PnP rescue fails -> MUST throw RegistrationIncomplete!
    {
      const Eigen::Matrix3d R0 = gt_poses[0].Rotation().toRotationMatrix();
      const Eigen::Vector3d c_bad = gt_poses[0].Center() + Eigen::Vector3d(0.0, 0.0, 0.35);
      gt_poses[bad_id].Set(Eigen::Quaterniond(R0).normalized(), -(R0 * c_bad));
      scene.images[bad_id].id = bad_id;
      scene.images[bad_id].camera = 0;
      scene.images[bad_id].name = "L/bad_2view_only.JPG";
      scene.images[bad_id].frame = kF + 1;
      scene.images[bad_id].week = 2400;
      scene.images[bad_id].seconds = double(kF) * 0.5 + 0.5;
      scene.images[bad_id].pose_seconds = double(kF) * 0.5 + 0.5;
      scene.images[bad_id].navigation_raw = c_bad;
    }

    std::mt19937 rng(777);
    std::uniform_real_distribution<double> ua(0.0, 2.0 * Pi), uz(-2.5, 2.5), ur(6.0, 10.0);
    std::vector<Eigen::Vector3d> pts;
    for (int k = 0; k < 1400; ++k) {
      const double a = ua(rng), r = ur(rng);
      pts.emplace_back(r * std::cos(a), r * std::sin(a), uz(rng));
    }
    // Add 60 dedicated 2-view-only points distributed across image 0 & bad_id's full FOV grid.
    const size_t dedicated_start = pts.size();
    for (int gx = 0; gx < 6; ++gx) {
      for (int gy = 0; gy < 6; ++gy) {
        const Eigen::Vector2d px(250.0 + gx * 220.0, 250.0 + gy * 220.0);
        const Eigen::Vector3d ray = cam0.Ray(px).normalized();
        const Eigen::Vector3d pt = gt_poses[0].Center() + gt_poses[0].Rotation().conjugate() * (ray * 5.0);
        pts.push_back(pt);
      }
    }

    std::vector<std::map<size_t, uint32_t>> img_pt_feat(static_cast<size_t>(n_imgs));
    for (int id = 0; id < n_imgs; ++id) {
      FeatureSet fset;
      fset.image = uint32_t(id);
      fset.dimension = 256;
      fset.retrieval.fill(0.0f);
      fset.retrieval[0] = 1.0f;
      const auto& cam = scene.cameras[scene.images[size_t(id)].camera];
      const size_t p_lo = (id == int(bad_id)) ? dedicated_start : 0;
      const size_t p_hi = (id == 0 || id == int(bad_id)) ? pts.size() : dedicated_start;
      for (size_t k = p_lo; k < p_hi; ++k) {
        const Eigen::Vector3d v = gt_poses[size_t(id)].Apply(pts[k]);
        if (v.z() <= 0.3)
          continue;
        const Eigen::Vector2d px = cam.Project(v);
        if (px.x() < 80 || px.x() >= cam.width - 80 || px.y() < 80 || px.y() >= cam.height - 80)
          continue;
        const uint32_t fid = uint32_t(fset.pixels.size());
        img_pt_feat[size_t(id)][k] = fid;
        fset.pixels.push_back({float(px.x()), float(px.y())});
        fset.normalized.push_back({float(px.x() / cam.width * 2 - 1), float(px.y() / cam.height * 2 - 1)});
        fset.scores.push_back(1.0f);
        fset.colors.push_back({128, 128, 128});
        for (int d = 0; d < 256; ++d)
          fset.descriptors.push_back(d == int(k % 256) ? 1.0f : 0.0f);
      }
      WriteFeatures(FeaturePath(tmp.path, uint32_t(id)), fset);
    }

    Json pairs_json = {{"pairs", Json::array()}};
    {
      MatchArchiveWriter writer(MatchesPath(tmp.path));
      auto emit = [&](uint32_t a, uint32_t b) {
        if (a > b)
          std::swap(a, b);
        MatchSet ms;
        ms.a = a;
        ms.b = b;
        for (const auto& [pt_id, fa] : img_pt_feat[a]) {
          const auto it = img_pt_feat[b].find(pt_id);
          if (it != img_pt_feat[b].end())
            ms.matches.push_back({fa, it->second, 0.95f});
        }
        if (ms.matches.size() >= 24) {
          writer.Append(ms);
          pairs_json["pairs"].push_back({a, b});
        }
      };
      for (int f = 0; f < kF; ++f) {
        for (int s : {1, 2}) {
          const int fn = (f + s) % kF;
          emit(uint32_t(2 * f), uint32_t(2 * fn));
          emit(uint32_t(2 * f + 1), uint32_t(2 * fn + 1));
        }
        emit(uint32_t(2 * f), uint32_t(2 * f + 1));
      }
      emit(0, bad_id);
      writer.Flush();
    }
    WriteJson(tmp.path / "cache/pairs.json", pairs_json);

    Json rep;
    bool threw_incomplete = false;
    try {
      Reconstruct(scene, tmp.path, 4, rep, false, false, 4);
    } catch (const RegistrationIncomplete& ex) {
      threw_incomplete = true;
      Require(std::find(ex.images.begin(), ex.images.end(), bad_id) != ex.images.end(),
              "RegistrationIncomplete must report bad_id after Stage 6 PnP rescue fails");
    }
    Require(threw_incomplete,
            "Stage 6 calibration rescue failure with allow_partial=false must throw "
            "RegistrationIncomplete instead of silently dropping bad_id");
  }
}

void TestGlobalSfmPeriodicSpatialAliasing() {
  Camera cam0;
  cam0.width = 1600;
  cam0.height = 1600;
  cam0.params = {520.0, 520.0, 800.0, 800.0, 0.0, 0.0, 0.0, 0.0};
  Camera cam1 = cam0;

  // Subtest 1: Periodic industrial corridor (substation bay pitch 13.0 m, step 3.35 m -> step=4
  // moves 13.40 m, matching bay k to bay k+1 with +0.40 m SAME-DIRECTION visual baseline & 0 deg
  // rotation error!) + 2 reversed step=1 pairs + true 300 m distant towers + 5 cm stereo L-R pairs.
  {
    constexpr int kF = 20;
    constexpr int kN = 2 * kF;
    constexpr double kStepM = 3.35;
    constexpr double kBayPitchM = 13.0;  // 4 * 3.35 - 13.0 = +0.40 m same-direction alias!
    // Camera L looks toward +Y (z_cam = +Y, x_cam = +X, y_cam = -Z); Camera R looks toward -Y.
    Eigen::Matrix3d R_L, R_R;
    R_L << 1, 0, 0, 0, 0, -1, 0, 1, 0;
    R_R << -1, 0, 0, 0, 0, -1, 0, -1, 0;
    const Eigen::Vector3d lev_l(0.0, 0.025, 0.0), lev_r(0.0, -0.025, 0.0);

    Scene scene;
    scene.images.resize(kN);
    scene.cameras = {cam0, cam1};
    Reconstruction model;
    model.cameras = {cam0, cam1};
    model.images.resize(kN);

    std::vector<Eigen::Matrix3d> gt_R(kN);
    std::vector<Eigen::Vector3d> gt_C(kN);
    std::vector<Eigen::Quaterniond> gt_body(kN, Eigen::Quaterniond::Identity());
    std::vector<RigFrame> rig_frames;
    for (int f = 0; f < kF; ++f) {
      const Eigen::Vector3d pb(double(f) * kStepM, 0.0, 0.0);
      const uint32_t il = uint32_t(2 * f), ir = uint32_t(2 * f + 1);
      gt_R[il] = R_L;
      gt_R[ir] = R_R;
      gt_C[il] = pb + lev_l;
      gt_C[ir] = pb + lev_r;
      for (uint32_t id : {il, ir}) {
        const uint32_t c = (id == il) ? 0u : 1u;
        scene.images[id].id = id;
        scene.images[id].camera = c;
        scene.images[id].frame = f;
        scene.images[id].seconds = double(f) * 2.0;
        scene.images[id].pose_seconds = scene.images[id].seconds;
        model.images[id].camera = c;
      }
      rig_frames.push_back(
          {il, ir, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    }

    // Build repeating bay landmarks every 13.0 m on both +Y and -Y sides (depth 4..14 m) +
    // distinct 300 m distant mountain/tower landmarks.
    std::mt19937 rng(20261225);
    std::uniform_real_distribution<double> ux_bay(-5.5, 5.5), uy_near(4.0, 14.0), uz_near(-2.0, 6.0);
    std::vector<Eigen::Vector3d> bay_template;
    for (int k = 0; k < 48; ++k)
      bay_template.emplace_back(ux_bay(rng), uy_near(rng), uz_near(rng));

    // Store landmarks indexed as (bay, side, template_idx) so bay k matches bay k+1 cleanly!
    constexpr int kNumBays = 8;
    std::vector<Eigen::Vector3d> pts;
    std::vector<std::tuple<int, int, int>> pt_meta;  // (bay, side:0=+Y/1=-Y, tpl)
    for (int b = -1; b < kNumBays; ++b) {
      for (int side = 0; side < 2; ++side) {
        for (int t = 0; t < int(bay_template.size()); ++t) {
          Eigen::Vector3d p = bay_template[size_t(t)];
          p.x() += double(b) * kBayPitchM;
          if (side == 1)
            p.y() = -p.y();
          pts.push_back(p);
          pt_meta.emplace_back(b, side, t);
        }
      }
    }
    const size_t far_begin = pts.size();
    std::uniform_real_distribution<double> ux_far(-60.0, 120.0), uz_far(5.0, 80.0);
    for (int k = 0; k < 60; ++k) {
      pts.emplace_back(ux_far(rng), 300.0, uz_far(rng));
      pt_meta.emplace_back(-99, 0, k);
    }

    std::vector<std::unordered_map<size_t, uint32_t>> img_pt_feat(kN);
    std::map<std::tuple<int, int, int>, size_t> meta_to_pt;
    for (size_t pid = 0; pid < pts.size(); ++pid)
      meta_to_pt[pt_meta[pid]] = pid;

    for (int i = 0; i < kN; ++i) {
      const Camera& cam = model.cameras[model.images[size_t(i)].camera];
      for (size_t pid = 0; pid < pts.size(); ++pid) {
        const Eigen::Vector3d v = gt_R[size_t(i)] * (pts[pid] - gt_C[size_t(i)]);
        if (v.z() <= 0.5)
          continue;
        // Keep near points within 22 m so cameras only see their own nearby bays cleanly.
        if (pid < far_begin && v.norm() > 22.0)
          continue;
        const Eigen::Vector2d px = cam.Project(v);
        if ((px - Eigen::Vector2d(800.0, 800.0)).norm() > 700.0)
          continue;
        const uint32_t fid = uint32_t(model.images[size_t(i)].pixels.size());
        model.images[size_t(i)].pixels.push_back(px);
        model.images[size_t(i)].points.push_back(NoPoint);
        img_pt_feat[size_t(i)][pid] = fid;
      }
    }

    auto make_true_pair = [&](uint32_t a, uint32_t b, bool far_only = false) -> Pair {
      Pair p;
      p.a = a;
      p.b = b;
      const Eigen::Matrix3d R_ba = gt_R[b] * gt_R[a].transpose();
      const Eigen::Vector3d t_raw = gt_R[b] * (gt_C[a] - gt_C[b]);
      p.relative.Set(Eigen::Quaterniond(R_ba).normalized(),
                     t_raw.norm() > 1e-9 ? t_raw.normalized() : Eigen::Vector3d(1, 0, 0));
      std::vector<double> angs;
      for (const auto& [pid, fa] : img_pt_feat[a]) {
        if (far_only && pid < far_begin)
          continue;
        const auto it = img_pt_feat[b].find(pid);
        if (it == img_pt_feat[b].end())
          continue;
        p.inliers.push_back({fa, it->second, 0.95f});
        const Eigen::Vector3d ua = (pts[pid] - gt_C[a]).normalized();
        const Eigen::Vector3d ub = (pts[pid] - gt_C[b]).normalized();
        angs.push_back(std::acos(std::clamp(ua.dot(ub), -1.0, 1.0)) * 180.0 / Pi);
      }
      p.angle = angs.empty() ? 0.0 : Quantile(angs, 0.5);
      return p;
    };

    // Build a periodic-alias pair: bay k in image a matched to bay k+1 in image b!
    auto make_alias_pair = [&](uint32_t a, uint32_t b, double visual_dx_m) -> Pair {
      Pair p;
      p.a = a;
      p.b = b;
      const Eigen::Matrix3d R_ba = gt_R[b] * gt_R[a].transpose();
      // Visual translation vector in cam b frame: t_ba = -R_b * (visual_dx, 0, 0)
      const Eigen::Vector3d t_vis = gt_R[b] * Eigen::Vector3d(-visual_dx_m, 0.0, 0.0);
      p.relative.Set(Eigen::Quaterniond(R_ba).normalized(), t_vis.normalized());
      std::vector<double> angs;
      for (const auto& [pid_a, fa] : img_pt_feat[a]) {
        if (pid_a >= far_begin)
          continue;
        const auto [bay, side, tpl] = pt_meta[pid_a];
        const auto m_it = meta_to_pt.find({bay + 1, side, tpl});
        if (m_it == meta_to_pt.end())
          continue;
        const size_t pid_b = m_it->second;
        const auto fb_it = img_pt_feat[b].find(pid_b);
        if (fb_it == img_pt_feat[b].end())
          continue;
        p.inliers.push_back({fa, fb_it->second, 0.95f});
        const Eigen::Vector3d ua = (pts[pid_a] - gt_C[a]).normalized();
        const Eigen::Vector3d ub = (pts[pid_b] - gt_C[b]).normalized();
        angs.push_back(std::acos(std::clamp(ua.dot(ub), -1.0, 1.0)) * 180.0 / Pi);
      }
      p.angle = angs.empty() ? 0.0 : Quantile(angs, 0.5);
      return p;
    };

    std::vector<Pair> pairs;
    std::vector<bool> is_alias;
    std::vector<bool> is_protected_control;
    // 1) True step=1 & step=2 on both lenses (except 2 right-lens step=1 pairs made reversed aliases!)
    for (int f = 0; f < kF; ++f) {
      for (int c = 0; c < 2; ++c) {
        if (f + 1 < kF) {
          const uint32_t a = uint32_t(2 * f + c), b = uint32_t(2 * (f + 1) + c);
          if (c == 1 && (f == 8 || f == 12)) {
            // Reversed step=1 alias: true baseline +3.35 m, visual matches reversed (-0.5 m)!
            Pair rev = make_true_pair(a, b);
            rev.relative.Set(rev.relative.Rotation(), -rev.relative.Translation());
            Require(rev.inliers.size() >= 24, "Reversed step=1 test pair must have >= 24 inliers");
            pairs.push_back(std::move(rev));
            is_alias.push_back(true);
            is_protected_control.push_back(false);
          } else {
            Pair tp = make_true_pair(a, b);
            Require(tp.inliers.size() >= 24, "True step=1 test pair must have >= 24 inliers");
            pairs.push_back(std::move(tp));
            is_alias.push_back(false);
            is_protected_control.push_back(false);
          }
        }
        if (f + 2 < kF) {
          Pair tp = make_true_pair(uint32_t(2 * f + c), uint32_t(2 * (f + 2) + c));
          if (tp.inliers.size() >= 24) {
            pairs.push_back(std::move(tp));
            is_alias.push_back(false);
            is_protected_control.push_back(false);
          }
        }
      }
    }
    // 2) Same-direction periodic step=4 aliases (13.40 m real vs +0.40 m visual baseline!)
    size_t num_scale_aliases = 0;
    for (int f = 0; f + 4 < kF; ++f) {
      for (int c = 0; c < 2; ++c) {
        Pair ap = make_alias_pair(uint32_t(2 * f + c), uint32_t(2 * (f + 4) + c),
                                  4.0 * kStepM - kBayPitchM);
        Require(ap.inliers.size() >= 24, "Periodic step=4 alias pair must have >= 24 inliers");
        pairs.push_back(std::move(ap));
        is_alias.push_back(true);
        is_protected_control.push_back(false);
        ++num_scale_aliases;
      }
    }
    Require(num_scale_aliases >= 20, "Must inject >= 20 same-direction periodic step=4 aliases");

    // 2b) Zero-phase periodic alias (real baseline 13.40 m, matched bays at identical phase ->
    // visual ray parallax ~0.0 deg < 2.0 deg, mimicking substation pair (113, 121)!).
    {
      const uint32_t a = 4, b = 12;  // frame 2 -> frame 6, cam 0, real dx = 13.40 m
      Pair zp;
      zp.a = a;
      zp.b = b;
      const Eigen::Matrix3d R_ba = gt_R[b] * gt_R[a].transpose();
      const Eigen::Vector3d t_vis = gt_R[b] * Eigen::Vector3d(-0.05, 0.0, 0.0);
      zp.relative.Set(Eigen::Quaterniond(R_ba).normalized(), t_vis.normalized());
      zp.angle = 0.4;
      size_t added = 0;
      for (const auto& [pid_a, fa] : img_pt_feat[a]) {
        if (pid_a >= far_begin || added >= 35)
          continue;
        // Project bay k+1 shifted by EXACT real step (13.40 m) into image b so ub == ua (0 deg
        // observed parallax!) while feature fa has true near depth 4..14 m from step=1 anchors!
        const Eigen::Vector3d p_zero_phase = pts[pid_a] + (gt_C[b] - gt_C[a]) +
                                             Eigen::Vector3d(-0.05, 0.0, 0.0);
        const Eigen::Vector3d vb = gt_R[b] * (p_zero_phase - gt_C[b]);
        if (vb.z() <= 0.5)
          continue;
        const Eigen::Vector2d pxb = cam0.Project(vb);
        if ((pxb - Eigen::Vector2d(800.0, 800.0)).norm() > 700.0)
          continue;
        const uint32_t fb = uint32_t(model.images[b].pixels.size());
        model.images[b].pixels.push_back(pxb);
        model.images[b].points.push_back(NoPoint);
        zp.inliers.push_back({fa, fb, 0.95f});
        ++added;
      }
      Require(zp.inliers.size() >= 24, "Zero-phase periodic alias must have >= 24 inliers");
      pairs.push_back(std::move(zp));
      is_alias.push_back(true);
      is_protected_control.push_back(false);
    }

    // 3) Negative control: true 300 m distant tower pair across step=4 (13.4 m) polluted with 8
    // double-anchored near-field outlier matches (e.g. moving vehicles) -> MUST KEEP!
    // (Verifies both distant-feature protection and 1-vote-per-match floor: 8 matches < 12 even
    // though both endpoints carry Pass 2 depth anchors.)
    {
      Pair far_p = make_true_pair(0, 8, true);
      Require(far_p.inliers.size() >= 24, "True 300 m distant pair must have >= 24 inliers");
      const Pair tmp_alias = make_alias_pair(0, 8, 4.0 * kStepM - kBayPitchM);
      Require(tmp_alias.inliers.size() >= 8, "Need >= 8 near-field matches for 8-match control");
      for (size_t k = 0; k < 8; ++k)
        far_p.inliers.push_back(tmp_alias.inliers[k]);
      pairs.push_back(std::move(far_p));
      is_alias.push_back(false);
      is_protected_control.push_back(true);
    }

    // 4) Negative control: tiny 5 cm L-R stereo pair with synthetic rim distortion -> MUST KEEP!
    {
      const uint32_t a = 2, b = 3;
      Pair lr;
      lr.a = a;
      lr.b = b;
      const Eigen::Matrix3d R_ba = gt_R[b] * gt_R[a].transpose();
      const Eigen::Vector3d t_raw = gt_R[b] * (gt_C[a] - gt_C[b]);
      lr.relative.Set(Eigen::Quaterniond(R_ba).normalized(), t_raw.normalized());
      lr.angle = 2.5;
      // Add 30 synthetic shared rim features perturbed by ~1.5 deg on camera b so naive scale
      // ratio on a 5 cm baseline would blow up to ~3 m unless tiny baselines are guarded!
      size_t added = 0;
      for (const auto& [pid, fa] : img_pt_feat[a]) {
        if (pid >= far_begin || added >= 30)
          continue;
        const Eigen::Vector3d p_rot =
            Eigen::AngleAxisd(1.5 * Pi / 180.0, Eigen::Vector3d::UnitZ()) * (pts[pid] - gt_C[b]);
        const Eigen::Vector3d vb = gt_R[b] * p_rot;
        // Pick arbitrary valid pixel on b by projecting mirrored point onto b's front hemisphere
        const Eigen::Vector3d vb_front(vb.x(), vb.y(), std::abs(vb.z()) + 1.0);
        const Eigen::Vector2d pxb = cam1.Project(vb_front);
        const uint32_t fb = uint32_t(model.images[b].pixels.size());
        model.images[b].pixels.push_back(pxb);
        model.images[b].points.push_back(NoPoint);
        lr.inliers.push_back({fa, fb, 0.9f});
        ++added;
      }
      pairs.push_back(std::move(lr));
      is_alias.push_back(false);
      is_protected_control.push_back(true);
    }

    const std::vector<Pair> orig_pairs = pairs;

    ImuPriorContext imu;
    imu.available = true;
    imu.body_rotation = gt_body;
    imu.boresight = {R_L, R_R};
    imu.verified = {true, true};

    GlobalRotationResult rot;
    rot.rotations = gt_R;
    rot.in_component.assign(kN, 1);
    rot.root_image = 0;
    rot.in_enh_rot_frame = true;
    rot.rig_rotation = R_R * R_L.transpose();
    rot.clean_pair_mask.assign(pairs.size(), 1);

    const Json filt = FilterMetricAliasPairs(scene, model, pairs, gt_C, imu, rig_frames, rot, 4);
    Require(filt.value("used", false), "FilterMetricAliasPairs must activate in ENH+IMU regime");
    Require(filt.value("rejected_direction", size_t(0)) == 2,
            "Expected exactly 2 direction-rejected reversed step=1 aliases, got " + filt.dump());
    Require(filt.value("rejected_scale", size_t(0)) == num_scale_aliases + 1,
            "Expected all step=4 scale + zero-phase aliases rejected by Pass 3, got " +
                filt.dump());

    size_t caught_aliases = 0, total_aliases = 0, false_pos = 0, ctrl_lost = 0;
    for (size_t i = 0; i < pairs.size(); ++i) {
      const bool kept = (rot.clean_pair_mask[i] != 0) && !pairs[i].inliers.empty();
      if (is_alias[i]) {
        ++total_aliases;
        if (!kept)
          ++caught_aliases;
      } else {
        if (!kept) {
          ++false_pos;
          if (is_protected_control[i])
            ++ctrl_lost;
        }
      }
    }
    Require(caught_aliases == total_aliases,
            "Must reject 100% of periodic/reversed alias pairs, caught " +
                std::to_string(caught_aliases) + "/" + std::to_string(total_aliases));
    Require(false_pos == 0 && ctrl_lost == 0,
            "Must not reject any true pairs or controls (false_pos=" + std::to_string(false_pos) +
                ", ctrl_lost=" + std::to_string(ctrl_lost) + ")");

    std::vector<Pair> clean_pairs;
    for (size_t i = 0; i < pairs.size(); ++i)
      if (rot.clean_pair_mask[i])
        clean_pairs.push_back(pairs[i]);
    Tracks graph(model, clean_pairs);
    const auto pos =
        SolveGlobalPositions(scene, model, clean_pairs, graph, gt_C, imu, rig_frames, rot, 4);
    double max_err = 0.0;
    for (int i = 0; i < kN; ++i)
      max_err = std::max(max_err, (pos.centers[size_t(i)] - gt_C[size_t(i)]).norm());
    Require(max_err < 0.05,
            "Filtered periodic corridor must recover true 64 m geometry (< 5 cm), got " +
                std::to_string(max_err) + " m");

    // Subtest 1b: Single-lens IMU {true, false} + synchronous rig must still catch 100% of aliases.
    {
      auto pairs_1imu = orig_pairs;
      ImuPriorContext imu1 = imu;
      imu1.verified = {true, false};
      GlobalRotationResult rot1 = rot;
      rot1.clean_pair_mask.assign(pairs_1imu.size(), 1);
      const Json f1 =
          FilterMetricAliasPairs(scene, model, pairs_1imu, gt_C, imu1, rig_frames, rot1, 4);
      Require(f1.value("used", false), "Single-lens IMU {true,false} must activate Stage 1b");
      Require(f1.value("rejected_direction", size_t(0)) == 2 &&
                  f1.value("rejected_scale", size_t(0)) == num_scale_aliases + 1,
              "Single-lens IMU must catch all aliases with 0 false positives, got " + f1.dump());
    }

    // Subtest 1c: No-op preconditions and malformed container size guards must return used=false
    // without mutating pairs or crashing.
    {
      auto check_noop = [&](const std::vector<Eigen::Vector3d>& nav_in,
                            const ImuPriorContext& imu_in, GlobalRotationResult rot_in,
                            const char* label) {
        auto p_copy = orig_pairs;
        const size_t before_inliers = p_copy[0].inliers.size();
        const Json f = FilterMetricAliasPairs(scene, model, p_copy, nav_in, imu_in, rig_frames,
                                              rot_in, 2);
        Require(!f.value("used", true), std::string("Expected Stage 1b no-op for ") + label);
        Require(p_copy[0].inliers.size() == before_inliers,
                std::string("No-op must not mutate pairs for ") + label);
      };
      GlobalRotationResult rot_ok = rot;
      rot_ok.clean_pair_mask.assign(orig_pairs.size(), 1);
      check_noop({}, imu, rot_ok, "empty navigation");
      GlobalRotationResult rot_no_enh = rot_ok;
      rot_no_enh.in_enh_rot_frame = false;
      check_noop(gt_C, imu, rot_no_enh, "non-ENH rotation frame");
      ImuPriorContext imu_none = imu;
      imu_none.verified = {false, false};
      check_noop(gt_C, imu_none, rot_ok, "unverified IMU");
      GlobalRotationResult rot_bad_sz = rot_ok;
      rot_bad_sz.rotations.pop_back();
      check_noop(gt_C, imu, rot_bad_sz, "mismatched rotations size");
    }

    // Subtest 1d: Single-frame 150 m POS glitch on reference lens 0 (frame 10, id=20) must NOT
    // pollute cum_path to saturate delta_drift to 5 m — a reversed step=2 alias (d_odom=6.7 m)
    // spanning frame 10 on lens 1 must still be rejected by Pass 1.
    {
      auto pairs_spk = orig_pairs;
      Pair rev_span = make_true_pair(19, 23);  // lens 1 frame 9 -> 11, d_odom = 6.70 m
      rev_span.relative.Set(rev_span.relative.Rotation(), -rev_span.relative.Translation());
      Require(rev_span.inliers.size() >= 24, "Reversed spanning step=2 pair needs >= 24 inliers");
      const size_t rev_idx = pairs_spk.size();
      pairs_spk.push_back(std::move(rev_span));

      std::vector<Eigen::Vector3d> spike_nav = gt_C;
      spike_nav[20] += Eigen::Vector3d(150.0, 0.0, 0.0);
      GlobalRotationResult rot_spk = rot;
      rot_spk.clean_pair_mask.assign(pairs_spk.size(), 1);
      const Json f_spk =
          FilterMetricAliasPairs(scene, model, pairs_spk, spike_nav, imu, rig_frames, rot_spk, 4);
      Require(f_spk.value("used", false), "POS spike test must activate Stage 1b");
      Require(rot_spk.clean_pair_mask[rev_idx] == 0 && pairs_spk[rev_idx].inliers.empty(),
              "150 m POS glitch must not saturate cum_path and blind Pass 1 on d_odom=6.7 m");
    }

    // Subtest 1e: Dropped frames on lens 0 (frames 3..5 omitted from rot.in_component) make
    // (frame 2, frame 6) step_rank == 1 with d_odom = 13.4 m > 8.0 m; Pass 2 must NOT accept it as
    // a short-step anchor edge, and Pass 3 must still reject the compressed alias (4, 12).
    {
      auto pairs_gap = orig_pairs;
      // Find the compressed step=4 alias pair (4, 12) (the first pair with a=4, b=12 and
      // angle >= 2 deg; zero-phase pair also has a=4, b=12 and must be rejected too).
      std::vector<size_t> gap_alias_indices;
      for (size_t i = 0; i < pairs_gap.size(); ++i)
        if (is_alias[i] && pairs_gap[i].a == 4 && pairs_gap[i].b == 12)
          gap_alias_indices.push_back(i);
      Require(gap_alias_indices.size() >= 2, "Expected compressed + zero-phase aliases on (4, 12)");
      GlobalRotationResult rot_gap = rot;
      rot_gap.clean_pair_mask.assign(pairs_gap.size(), 1);
      for (int f = 3; f <= 5; ++f)
        rot_gap.in_component[size_t(2 * f)] = 0;  // lens 0 frames 3,4,5 missing; lens 1 bridges!
      const Json f_gap =
          FilterMetricAliasPairs(scene, model, pairs_gap, gt_C, imu, rig_frames, rot_gap, 4);
      Require(f_gap.value("used", false), "Dropped-frame gap test must activate Stage 1b");
      for (size_t idx : gap_alias_indices) {
        Require(rot_gap.clean_pair_mask[idx] == 0 && pairs_gap[idx].inliers.empty(),
                "Cross-gap step_rank==1 alias (4, 12) with d_odom=13.4 m must be rejected");
      }
    }

    // Subtest 1f: Direct regression test for SolveGlobalPositions Step 2b good_obs filtering —
    // bypass Stage 1b and link clean multi-view tracks observed by frames 0..3 to mismatched
    // parallel-ray features on far frame 18 (id=36, 60.3 m away). Widest-parallax triangulation
    // still recovers the true 3D point near frame 0..3, while the DSU-merged observation on
    // frame 36 disagrees by > 90 deg (> 20 deg gate). Without `st.obs = std::move(good_obs)`,
    // those ~30 leaked outlier rays overwhelm Pass 1 HuberLoss and yank frame 36 by meters.
    {
      std::vector<Pair> dsu_dirty_pairs;
      for (size_t i = 0; i < orig_pairs.size(); ++i) {
        if (!is_alias[i] && !is_protected_control[i])
          dsu_dirty_pairs.push_back(orig_pairs[i]);
      }
      Pair dsu_poison;
      dsu_poison.a = 0;   // frame 0, lens 0 (x = 0 m)
      dsu_poison.b = 36;  // frame 18, lens 0 (x = 60.3 m)
      dsu_poison.relative.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-1.0, 0.0, 0.0));
      dsu_poison.angle = 1.0;  // < 1.5 deg so Step 2a P_orth does not touch C_init
      // Collect near-field features on frame 0 that are also seen by frame 2 (wide true parallax)
      // and pair each with a forward-looking feature on frame 36 whose ray is nearly parallel to
      // frame 0's ray (so (0, 36) is NOT chosen as widest-parallax seed, while ray(36) misses the
      // true 3D point near x=0..6 m by > 90 deg!).
      std::vector<std::pair<uint32_t, Eigen::Vector3d>> f36_feats;
      for (const auto& [pid36, fb] : img_pt_feat[36]) {
        if (pid36 < far_begin)
          f36_feats.emplace_back(fb, (pts[pid36] - gt_C[36]).normalized());
      }
      std::vector<uint8_t> used_fb(model.images[36].pixels.size(), 0);
      for (const auto& [pid0, fa] : img_pt_feat[0]) {
        if (pid0 >= far_begin || img_pt_feat[2].find(pid0) == img_pt_feat[2].end())
          continue;
        const Eigen::Vector3d ua = (pts[pid0] - gt_C[0]).normalized();
        uint32_t best_fb = UINT32_MAX;
        double best_dot = 0.90;  // nearly parallel ray (< 25 deg) so (0, 36) never beats true seed
        for (const auto& [fb, ub] : f36_feats) {
          if (used_fb[fb])
            continue;
          const double d = ua.dot(ub);
          if (d > best_dot) {
            best_dot = d;
            best_fb = fb;
          }
        }
        if (best_fb != UINT32_MAX) {
          used_fb[best_fb] = 1;
          dsu_poison.inliers.push_back({fa, best_fb, 0.9f});
          if (dsu_poison.inliers.size() >= 30)
            break;
        }
      }
      Require(dsu_poison.inliers.size() >= 20,
              "Must build >= 20 DSU-merged >90 deg outlier observations for Step 2b test, got " +
                  std::to_string(dsu_poison.inliers.size()));
      dsu_dirty_pairs.push_back(std::move(dsu_poison));

      GlobalRotationResult rot_dirty;
      rot_dirty.rotations = gt_R;
      rot_dirty.in_component.assign(kN, 0);
      for (int f = 0; f < kF; ++f)
        rot_dirty.in_component[size_t(2 * f)] = 1;  // single-lens corridor (no zero-turn rig nullspace)
      rot_dirty.root_image = 0;
      rot_dirty.in_enh_rot_frame = true;
      rot_dirty.rig_rotation = R_R * R_L.transpose();
      rot_dirty.clean_pair_mask.assign(dsu_dirty_pairs.size(), 1);
      Tracks dirty_graph(model, dsu_dirty_pairs);
      const std::vector<RigFrame> no_rigs;
      const auto pos_dirty = SolveGlobalPositions(scene, model, dsu_dirty_pairs, dirty_graph, gt_C,
                                                  imu, no_rigs, rot_dirty, 4);
      double max_dirty_err = 0.0;
      for (int f = 0; f < kF; ++f) {
        const size_t id = size_t(2 * f);
        max_dirty_err = std::max(max_dirty_err, (pos_dirty.centers[id] - gt_C[id]).norm());
      }
      Require(max_dirty_err < 0.05,
              "Step 2b good_obs gate must isolate DSU-merged outlier rays (< 5 cm), got " +
                  std::to_string(max_dirty_err) + " m");
    }
  }

  // Subtest 2: Negative controls — 3.3 m bent SLAM closed loop & 25 cm isolated POS glitch MUST
  // have ZERO false rejections in FilterMetricAliasPairs.
  {
    constexpr int kF = 40;
    constexpr int kN = 2 * kF;
    const double radius = 8.0;
    const std::array<Eigen::Matrix3d, 2> gt_bore = {
        (Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(-0.4, Eigen::Vector3d::UnitZ()))
            .toRotationMatrix(),
        (Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()))
            .toRotationMatrix()};
    const Eigen::Vector3d lev_l(0.0, 0.06, 0.0), lev_r(0.0, -0.06, 0.0);

    std::vector<Eigen::Matrix3d> gt_R(kN);
    std::vector<Eigen::Vector3d> gt_C(kN);
    std::vector<Eigen::Quaterniond> gt_body(kN);
    Scene scene;
    scene.images.resize(kN);
    scene.cameras = {cam0, cam1};
    Reconstruction model;
    model.cameras = {cam0, cam1};
    model.images.resize(kN);
    std::vector<RigFrame> rig_frames;
    for (int f = 0; f < kF; ++f) {
      const double yaw = 2.0 * Pi * (double(f) / double(kF));
      const Eigen::Vector3d pb(radius * std::cos(yaw), radius * std::sin(yaw),
                               0.15 * std::sin(2.0 * yaw));
      const Eigen::Quaterniond qb =
          (Eigen::AngleAxisd(yaw + 0.5 * Pi, Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(0.5 * Pi, Eigen::Vector3d::UnitX()) *
           Eigen::AngleAxisd(0.05 * std::sin(3.0 * yaw), Eigen::Vector3d::UnitY()))
              .normalized();
      for (int c = 0; c < 2; ++c) {
        const uint32_t id = uint32_t(2 * f + c);
        gt_body[id] = qb;
        gt_R[id] = gt_bore[size_t(c)] * qb.toRotationMatrix().transpose();
        gt_C[id] = pb + qb * (c == 0 ? lev_l : lev_r);
        scene.images[id].id = id;
        scene.images[id].camera = uint32_t(c);
        scene.images[id].frame = f;
        scene.images[id].seconds = double(f) * 0.5;
        scene.images[id].pose_seconds = double(f) * 0.5;
        model.images[id].camera = uint32_t(c);
      }
      rig_frames.push_back({uint32_t(2 * f), uint32_t(2 * f + 1), 0.0, true,
                            Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<double> uang(0.0, 2.0 * Pi), ur_in(1.5, 5.5), ur_out(10.5, 16.0),
        uz(-3.5, 4.5);
    std::vector<Eigen::Vector3d> pts;
    for (int k = 0; k < 900; ++k) {
      const double a = uang(rng);
      const double rad = (k % 2 == 0) ? ur_in(rng) : ur_out(rng);
      pts.emplace_back(rad * std::cos(a), rad * std::sin(a), uz(rng));
    }
    std::vector<std::unordered_map<size_t, uint32_t>> img_pt_feat(kN);
    for (int i = 0; i < kN; ++i) {
      const Camera& c = model.cameras[model.images[size_t(i)].camera];
      for (size_t k = 0; k < pts.size(); ++k) {
        const Eigen::Vector3d v = gt_R[size_t(i)] * (pts[k] - gt_C[size_t(i)]);
        if (v.z() <= 0.35 || v.norm() > 40.0)
          continue;
        const Eigen::Vector2d px = c.Project(v);
        if ((px - Eigen::Vector2d(800.0, 800.0)).norm() > 720.0)
          continue;
        const uint32_t fi = uint32_t(model.images[size_t(i)].pixels.size());
        model.images[size_t(i)].pixels.push_back(px);
        model.images[size_t(i)].points.push_back(NoPoint);
        img_pt_feat[size_t(i)][k] = fi;
      }
    }
    std::vector<Pair> base_pairs;
    for (int f = 0; f < kF; ++f) {
      auto add_edge = [&](uint32_t a, uint32_t b) {
        Pair p;
        p.a = a;
        p.b = b;
        const Eigen::Matrix3d R_ba = gt_R[b] * gt_R[a].transpose();
        const Eigen::Vector3d t_raw = gt_R[b] * (gt_C[a] - gt_C[b]);
        p.relative.Set(Eigen::Quaterniond(R_ba).normalized(), t_raw.normalized());
        std::vector<double> angs;
        for (const auto& [k, fa] : img_pt_feat[a]) {
          const auto it = img_pt_feat[b].find(k);
          if (it == img_pt_feat[b].end())
            continue;
          p.inliers.push_back({fa, it->second, 0.95f});
          const Eigen::Vector3d ua = (pts[k] - gt_C[a]).normalized();
          const Eigen::Vector3d ub = (pts[k] - gt_C[b]).normalized();
          angs.push_back(std::acos(std::clamp(ua.dot(ub), -1.0, 1.0)) * 180.0 / Pi);
        }
        if (p.inliers.size() >= 20) {
          p.angle = Quantile(angs, 0.5);
          base_pairs.push_back(std::move(p));
        }
      };
      for (int s : {1, 2}) {
        const int fn = (f + s) % kF;
        add_edge(uint32_t(2 * f), uint32_t(2 * fn));
        add_edge(uint32_t(2 * f + 1), uint32_t(2 * fn + 1));
      }
      add_edge(uint32_t(2 * f), uint32_t(2 * f + 1));
    }

    // 2a: 3.3 m bent SLAM loop
    std::vector<Eigen::Vector3d> bent_nav(kN);
    std::vector<Eigen::Quaterniond> bent_body(kN);
    for (int f = 0; f < kF; ++f) {
      const double bend_rad = (25.0 * Pi / 180.0) * (double(f) / double(kF - 1));
      const Eigen::Quaterniond q_bend(Eigen::AngleAxisd(bend_rad, Eigen::Vector3d::UnitZ()));
      for (int c = 0; c < 2; ++c) {
        const size_t id = size_t(2 * f + c);
        bent_body[id] = (q_bend * gt_body[id]).normalized();
        bent_nav[id] = (f == 0) ? gt_C[id]
                                : (bent_nav[size_t(2 * (f - 1) + c)] +
                                   q_bend * (gt_C[id] - gt_C[size_t(2 * (f - 1) + c)]));
      }
    }
    {
      auto pairs = base_pairs;
      ImuPriorContext imu;
      imu.available = true;
      imu.body_rotation = bent_body;
      imu.boresight = gt_bore;
      imu.verified = {true, true};
      GlobalRotationResult rot;
      rot.rotations = gt_R;
      rot.in_component.assign(kN, 1);
      rot.root_image = 0;
      rot.in_enh_rot_frame = true;
      rot.rig_rotation = gt_bore[1] * gt_bore[0].transpose();
      rot.clean_pair_mask.assign(pairs.size(), 1);
      const Json filt =
          FilterMetricAliasPairs(scene, model, pairs, bent_nav, imu, rig_frames, rot, 4);
      Require(filt.value("used", false), "Bent SLAM control must run FilterMetricAliasPairs");
      Require(filt.value("rejected_direction", size_t(1)) == 0 &&
                  filt.value("rejected_scale", size_t(1)) == 0,
              "Bent 3.3 m SLAM loop must have 0 false rejections, got " + filt.dump());
    }

    // 2b: 25 cm isolated POS glitch at frame 20
    std::vector<Eigen::Vector3d> glitch_nav = gt_C;
    for (int f = 20; f < kF; ++f) {
      glitch_nav[size_t(2 * f)] += Eigen::Vector3d(0.25, 0.0, 0.0);
      glitch_nav[size_t(2 * f + 1)] += Eigen::Vector3d(0.25, 0.0, 0.0);
    }
    {
      auto pairs = base_pairs;
      ImuPriorContext imu;
      imu.available = true;
      imu.body_rotation = gt_body;
      imu.boresight = gt_bore;
      imu.verified = {true, true};
      GlobalRotationResult rot;
      rot.rotations = gt_R;
      rot.in_component.assign(kN, 1);
      rot.root_image = 0;
      rot.in_enh_rot_frame = true;
      rot.rig_rotation = gt_bore[1] * gt_bore[0].transpose();
      rot.clean_pair_mask.assign(pairs.size(), 1);
      const Json filt =
          FilterMetricAliasPairs(scene, model, pairs, glitch_nav, imu, rig_frames, rot, 4);
      Require(filt.value("used", false), "POS glitch control must run FilterMetricAliasPairs");
      Require(filt.value("rejected_direction", size_t(1)) == 0 &&
                  filt.value("rejected_scale", size_t(1)) == 0,
              "25 cm POS glitch must have 0 false rejections, got " + filt.dump());
    }

    // 2c: Non-yaw progressive translation drift (1.56 m residual in C_odom across 50 m loop)
    // actively triggers Pass 3 (d_odom ~2.81 m > delta_drift ~2.01 m) and verifies that
    // path-length scaling 0.03 * L_ab protects genuine loop closures from false rejection.
    std::vector<Eigen::Vector3d> trans_drift_nav = gt_C;
    for (int f = 0; f < kF; ++f) {
      const Eigen::Vector3d d(0.0, -0.04 * double(f), 0.0);
      trans_drift_nav[size_t(2 * f)] += d;
      trans_drift_nav[size_t(2 * f + 1)] += d;
    }
    {
      auto pairs = base_pairs;
      ImuPriorContext imu;
      imu.available = true;
      imu.body_rotation = gt_body;
      imu.boresight = gt_bore;
      imu.verified = {true, true};
      GlobalRotationResult rot;
      rot.rotations = gt_R;
      rot.in_component.assign(kN, 1);
      rot.root_image = 0;
      rot.in_enh_rot_frame = true;
      rot.rig_rotation = gt_bore[1] * gt_bore[0].transpose();
      rot.clean_pair_mask.assign(pairs.size(), 1);
      const Json filt = FilterMetricAliasPairs(scene, model, pairs, trans_drift_nav, imu,
                                               rig_frames, rot, 4);
      Require(filt.value("used", false), "Non-yaw drift control must run FilterMetricAliasPairs");
      Require(filt.value("rejected_direction", size_t(1)) == 0 &&
                  filt.value("rejected_scale", size_t(1)) == 0,
              "1.56 m non-yaw loop drift must be protected by delta_drift(L_ab), got " +
                  filt.dump());
    }

    // 2d: Non-reference lens extending beyond ref_seq.front() and ref_seq.back() under non-yaw
    // drift: lens 0 omits frames 0..3 (36 frames, still ref_cid) while lens 1 omits frames 10..17
    // (32 frames, starts earlier than ref_seq.front()) so cum_path must extrapolate via lens 1
    // rather than clamping to a constant.
    {
      auto pairs = base_pairs;
      ImuPriorContext imu;
      imu.available = true;
      imu.body_rotation = gt_body;
      imu.boresight = gt_bore;
      imu.verified = {true, true};
      GlobalRotationResult rot;
      rot.rotations = gt_R;
      rot.in_component.assign(kN, 1);
      for (int f = 0; f < 4; ++f)
        rot.in_component[size_t(2 * f)] = 0;  // lens 0 starts at f=4 (36 frames -> ref_cid=0)
      for (int f = 10; f < 18; ++f)
        rot.in_component[size_t(2 * f + 1)] = 0;  // lens 1 has 32 frames, extends earlier (f=0..3)
      rot.root_image = 8;
      rot.in_enh_rot_frame = true;
      rot.rig_rotation = gt_bore[1] * gt_bore[0].transpose();
      rot.clean_pair_mask.assign(pairs.size(), 1);
      const Json filt = FilterMetricAliasPairs(scene, model, pairs, trans_drift_nav, imu,
                                               rig_frames, rot, 4);
      Require(filt.value("used", false), "Extrapolated non-ref lens control must activate Stage 1b");
      Require(filt.value("rejected_direction", size_t(1)) == 0 &&
                  filt.value("rejected_scale", size_t(1)) == 0,
              "Extrapolated non-ref lens tail under loop drift must have 0 false rejections, got " +
                  filt.dump());
    }
  }
}

void TestCorePrepareSquareModelInput() {
  // 1) Near-square dual-fisheye crop (aspect 1.0099 <= 1.05): direct Area resize, zero padding.
  {
    Image near_sq = Image::Create(1024, 1014, 3, PixelType::U8, false);
    for (int y = 0; y < near_sq.height; ++y) {
      uint8_t* row = near_sq.Row<uint8_t>(y);
      for (int x = 0; x < near_sq.width; ++x) {
        row[3 * x] = 40;
        row[3 * x + 1] = 120;
        row[3 * x + 2] = 200;
      }
    }
    SquareInputTransform t;
    const Image out = PrepareSquareModelInput(near_sq, 1008, t);
    Require(out.width == 1008 && out.height == 1008 && out.channels == 3 && out.type == PixelType::U8,
            "Direct square input must be 1008x1008 U8 RGB");
    Require(!t.letterboxed && t.size == 1008 && t.pad_x == 0 && t.pad_y == 0 &&
                t.content_w == 1008 && t.content_h == 1008,
            "Near-square input <= 1.05 aspect must not letterbox");
    const uint8_t* p = &out.At<uint8_t>(500, 500, 0);
    Require(p[0] == 40 && p[1] == 120 && p[2] == 200, "Direct resize pixel value mismatch");
  }
  // 2) Wide aspect 2:1 (> 1.05): neutral-gray (128,128,128) vertical letterbox.
  {
    Image wide = Image::Create(160, 80, 3, PixelType::U8, false);
    for (int y = 0; y < wide.height; ++y) {
      uint8_t* row = wide.Row<uint8_t>(y);
      for (int x = 0; x < wide.width; ++x) {
        row[3 * x] = 200;
        row[3 * x + 1] = 50;
        row[3 * x + 2] = 10;
      }
    }
    SquareInputTransform t;
    const Image out = PrepareSquareModelInput(wide, 64, t);
    Require(out.width == 64 && out.height == 64 && out.channels == 3 && out.type == PixelType::U8,
            "Letterboxed wide output must be 64x64 U8 RGB");
    Require(t.letterboxed && t.size == 64 && t.content_w == 64 && t.content_h == 32 &&
                t.pad_x == 0 && t.pad_y == 16,
            "Wide 2:1 letterbox transform must center 64x32 inside 64x64");
    for (int y : {0, 15, 48, 63}) {
      const uint8_t* p = &out.At<uint8_t>(y, 32, 0);
      Require(p[0] == 128 && p[1] == 128 && p[2] == 128,
              "Wide letterbox padding must be neutral gray (128,128,128)");
    }
    for (int y : {16, 32, 47}) {
      const uint8_t* p = &out.At<uint8_t>(y, 32, 0);
      Require(p[0] == 200 && p[1] == 50 && p[2] == 10,
              "Wide letterbox content region must preserve resized RGB");
    }
  }
  // 3) Tall aspect 1:2 (> 1.05): neutral-gray horizontal pillarbox.
  {
    Image tall = Image::Create(80, 160, 3, PixelType::U8, false);
    std::memset(tall.bytes.data(), 20, tall.bytes.size());
    SquareInputTransform t;
    const Image out = PrepareSquareModelInput(tall, 64, t);
    Require(t.letterboxed && t.content_w == 32 && t.content_h == 64 &&
                t.pad_x == 16 && t.pad_y == 0,
            "Tall 1:2 letterbox transform must center 32x64 inside 64x64");
    for (int x : {0, 15, 48, 63}) {
      const uint8_t* p = &out.At<uint8_t>(32, x, 0);
      Require(p[0] == 128 && p[1] == 128 && p[2] == 128,
              "Tall pillarbox padding must be neutral gray (128,128,128)");
    }
    const uint8_t* c = &out.At<uint8_t>(32, 32, 0);
    Require(c[0] == 20 && c[1] == 20 && c[2] == 20, "Tall content region mismatch");
  }
  // 4) PlanSquareInputTransform boundary parity & invalid argument guards.
  {
    const SquareInputTransform at_limit = PlanSquareInputTransform(2121, 2020, 1008);
    Require(!at_limit.letterboxed && at_limit.content_w == 1008 && at_limit.content_h == 1008,
            "Exact 1.05 aspect must map directly without letterbox");
    const SquareInputTransform over_limit = PlanSquareInputTransform(1061, 1010, 1008);
    Require(over_limit.letterboxed && over_limit.content_w == 1008 && over_limit.content_h < 1008,
            "Aspect > 1.05 must letterbox");
    SquareInputTransform t;
    Image gray = Image::Create(32, 32, 1, PixelType::U8, true);
    Image rgb = Image::Create(32, 32, 3, PixelType::U8, true);
    bool threw = false;
    try { (void)PrepareSquareModelInput(ImageView{}, 64, t); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "Empty image must throw");
    threw = false;
    try { (void)PrepareSquareModelInput(gray, 64, t); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "1-channel image must throw");
    threw = false;
    try { (void)PrepareSquareModelInput(rgb, 0, t); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "Non-positive target_size must throw");
    threw = false;
    try { (void)PrepareSquareModelInput(rgb, 64, t, 0.9); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "max_direct_aspect < 1.0 must throw");
  }
}

void TestGpuBaPackingAndPriorSubproblemParity() {
  Camera cam0;
  cam0.width = 3000;
  cam0.height = 4000;
  cam0.params = {970.0, 970.0, 1500.0, 2000.0, -0.03, 0.002, -0.001, 0.0002};
  Camera cam1 = cam0;
  cam1.params[0] = 965.0;
  cam1.params[1] = 965.0;

  // Case A: 6D non-metric (gauge_image=0 constant), stage="focal", fixed_points, prior-only pair.
  {
    Reconstruction m;
    m.cameras = {cam0, cam1};
    m.gauge_image = 0;
    m.scale_image = 1;
    m.gauge_baseline = 0.5;
    m.images.resize(8);
    for (uint32_t i = 0; i < 8; ++i) {
      m.images[i].camera = i % 2;
      m.images[i].registered = true;
      const Eigen::Vector3d center(0.5 * double(i / 2), 0.1 * double(i % 2), 0.0);
      const Eigen::Quaterniond q(
          Eigen::AngleAxisd(0.05 * double(i / 2), Eigen::Vector3d::UnitY()));
      m.images[i].pose.Set(q, -(q * center));
    }
    // Add 3 points observed by images {0..3} and {4..7} separately -> pair (3,5) coupled ONLY
    // by RelativePositionPrior with zero shared 3D points!
    auto add_pt = [&](const Eigen::Vector3d& xyz, const std::vector<uint32_t>& imgs) {
      ModelPoint pt;
      pt.xyz = xyz;
      const uint64_t pid = m.points.size();
      for (uint32_t id : imgs) {
        const Eigen::Vector3d v = m.images[id].pose.Apply(xyz);
        const Eigen::Vector2d px = m.cameras[m.images[id].camera].Project(v);
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(pid);
        pt.track.push_back({id, fid});
      }
      m.points.push_back(std::move(pt));
    };
    add_pt({0.2, 0.1, 4.0}, {3, 1, 0, 2});  // unsorted images -> packer must sort by f_blk
    add_pt({-0.3, 0.2, 5.0}, {0, 2, 3});
    add_pt({1.2, -0.1, 4.5}, {4, 5, 6, 7});

    OptimizationOptions opt;
    opt.workers = 2;
    opt.fixed_points.insert(0);
    opt.frames = {{0, 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()},
                  {2, 3, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()},
                  {4, 5, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()},
                  {6, 7, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()}};
    opt.relative_positions = {{3, 5, Eigen::Vector3d(0.6, 0.0, 0.0), 0.02}};
    opt.body_relative_positions = {{1, 3, Eigen::Vector3d(0.45, 0.05, 0.0), 0.02}};
    opt.relative_rotations = {{0, 2, Eigen::Quaterniond::Identity(), 0.01}};
    opt.planes = {{1, Eigen::Vector3d(-0.3, 0.2, 5.02), Eigen::Vector3d(0, 0, 1), 0.01},
                  {1, Eigen::Vector3d(-0.32, 0.2, 5.0), Eigen::Vector3d(1, 0, 0), 0.02}};

    const GpuBaPackedProblem packed = PackGpuBaProblem(m, {cam0, cam1}, "focal", opt);
    Require(!packed.shutter, "Case A must be non-shutter");
    Require(packed.images[0].f_blk == -1 && packed.images[0].tangent_dim == 0,
            "Gauge image 0 in non-metric BA must be constant (f_blk == -1)");
    Require(packed.images[1].f_blk == 0 && packed.images[1].tangent_dim == 6,
            "Image 1 must have 6D tangent");
    Require(packed.cameras[0].tangent_dim == 4 && packed.cameras[1].tangent_dim == 4,
            "Focal stage must expose 4 camera tangent dims per camera");
    Require(packed.rig_f_blk >= 0, "Rig block must be active");
    Require(packed.tracks.size() == 3, "Expected 3 packed tracks");
    bool saw_fixed = false, saw_multi_plane = false;
    for (const auto& tr : packed.tracks) {
      if (tr.is_fixed)
        saw_fixed = true;
      if (tr.plane_count == 2)
        saw_multi_plane = true;
      for (int k = 1; k < tr.obs_count; ++k) {
        Require(packed.obs[tr.obs_begin + k - 1].img_f_blk <=
                    packed.obs[tr.obs_begin + k].img_f_blk,
                "Observations within a track must be sorted by img_f_blk");
      }
    }
    Require(saw_fixed, "Fixed point flag missing in packed tracks");
    Require(saw_multi_plane, "Multi-plane CSR missing in packed tracks");

    GpuBaPriorSubproblem prior(packed, m, {cam0, cam1}, "focal", opt);
    std::vector<double> ones(packed.total_f_tangent_dim, 1.0);
    double cost_prior = 0.0;
    std::vector<double> grad_prior, diag_prior;
    GpuBaPriorHessianBlocks h_blocks;
    Require(prior.EvaluateLinearized(ones, &cost_prior, &grad_prior, &diag_prior, &h_blocks),
            "PriorSubproblem EvaluateLinearized failed");
    Require(int(grad_prior.size()) == packed.total_f_tangent_dim,
            "PriorSubproblem gradient size mismatch");
    const int fb3 = packed.images[3].f_blk;
    const int fb5 = packed.images[5].f_blk;
    const auto pair35 = std::make_pair(std::min(fb3, fb5), std::max(fb3, fb5));
    const auto& pairs = prior.BlockPairs();
    Require(std::find(pairs.begin(), pairs.end(), pair35) != pairs.end(),
            "PriorSubproblem BlockPairs must include prior-only coupled pair (3,5)");
    Require(cost_prior > 0.0 && std::isfinite(cost_prior), "PriorSubproblem cost invalid");
  }

  // Case B: 12D rolling-shutter with 38 images -> tracks spanning Buckets 0 (k=3), 1 (k=12),
  // 2 (k=36), mixed v_var (image 37 unconstrained -> 9D tangent vs 12D), and full shutter priors.
  {
    constexpr uint32_t kN = 38;
    Reconstruction m;
    m.cameras = {cam0, cam1};
    m.images.resize(kN);
    ShutterMotion motion;
    motion.axis = 0;
    motion.readout = {0.02, -0.02};
    motion.rotation.assign(kN, Eigen::Vector3d(0.005, -0.003, 0.002));
    motion.velocity.assign(kN, Eigen::Vector3d(0.4, 0.0, 0.1));
    std::vector<Eigen::Vector3d> nav(kN);
    std::vector<Eigen::Vector3d> imu_omega(kN, Eigen::Vector3d(0.2, -0.1, 0.05));
    for (uint32_t i = 0; i < kN; ++i) {
      m.images[i].camera = i % 2;
      m.images[i].registered = true;
      nav[i] = Eigen::Vector3d(0.08 * double(i / 2), 0.12 * double(i % 2), 0.0);
      m.images[i].pose.Set(Eigen::Quaterniond::Identity(), -nav[i]);
    }
    auto add_shutter_pt = [&](const Eigen::Vector3d& xyz, uint32_t count) {
      ModelPoint pt;
      pt.xyz = xyz;
      const uint64_t pid = m.points.size();
      for (uint32_t id = 0; id < count; ++id) {
        const auto& c = m.cameras[m.images[id].camera];
        const Eigen::Vector3d v = m.images[id].pose.Apply(xyz);
        const Eigen::Vector2d px = c.Project(v);
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(pid);
        pt.track.push_back({id, fid});
      }
      m.points.push_back(std::move(pt));
    };
    add_shutter_pt({0.5, 0.1, 6.0}, 3);   // Bucket 0
    add_shutter_pt({0.8, -0.2, 7.0}, 12); // Bucket 1
    add_shutter_pt({1.0, 0.0, 9.0}, 36);  // Bucket 2
    // Ensure images 36 & 37 are also used
    add_shutter_pt({1.4, 0.1, 8.0}, 38);  // Bucket 2

    OptimizationOptions opt;
    opt.workers = 2;
    opt.navigation = nav;
    opt.shutter = &motion;
    opt.imu_omega = imu_omega;
    for (uint32_t i = 0; i + 1 < kN; i += 2)
      opt.frames.push_back(
          {i, i + 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    // Constrain velocity on 0..36 only -> image 37 stays 9D tangent!
    for (uint32_t i = 0; i < kN - 1; ++i)
      opt.shutter_velocities.push_back({i, Eigen::Vector3d(0.45, 0.0, 0.1), 0.035});
    for (uint32_t i = 0; i + 2 < kN - 1; i += 2)
      opt.kinematic_pairs.push_back({i, i + 2, 0.5});

    const GpuBaPackedProblem packed = PackGpuBaProblem(m, {cam0, cam1}, "principal", opt);
    Require(packed.shutter, "Case B must be shutter");
    Require(packed.images[0].tangent_dim == 12, "Constrained velocity image must be 12D");
    Require(packed.images[kN - 1].tangent_dim == 9, "Unconstrained velocity image must be 9D");
    Require(packed.cameras[0].tangent_dim == 9 && packed.cameras[1].tangent_dim == 9,
            "Principal shutter camera must be 9D");
    Require(packed.bucket_counts[0] == 1 && packed.bucket_counts[1] == 1 &&
                packed.bucket_counts[2] == 2,
            "Expected bucket counts (1, 1, 2)");
    Require(CanUseGpuBa(packed), "Small synthetic shutter problem must fit GPU VRAM");

    GpuBaPriorSubproblem prior(packed, m, {cam0, cam1}, "principal", opt);
    std::vector<double> ones(packed.total_f_tangent_dim, 1.0);
    double cost_prior = 0.0;
    std::vector<double> grad_prior, diag_prior;
    GpuBaPriorHessianBlocks h_blocks;
    Require(prior.EvaluateLinearized(ones, &cost_prior, &grad_prior, &diag_prior, &h_blocks),
            "Case B PriorSubproblem EvaluateLinearized failed");
    double cost_only = 0.0;
    Require(prior.EvaluateCost(&cost_only), "Case B PriorSubproblem EvaluateCost failed");
    RequireNearScalar(cost_only, cost_prior, 1e-12 * std::max(1.0, std::abs(cost_prior)),
                      "Cost-only must match linearized cost");
  }
}

void TestGpuBaNormalEquationsMatchCeres6DAnd12D() {
  Camera cam0;
  cam0.width = 3000;
  cam0.height = 4000;
  cam0.params = {970.0, 970.0, 1500.0, 2000.0, -0.03, 0.002, -0.001, 0.0002};
  Camera cam1 = cam0;
  cam1.params[0] = 965.0;
  cam1.params[1] = 965.0;
  cam1.params[2] = 1492.0;
  cam1.params[3] = 2010.0;

  // Build reference Ceres normal equations (cost, g_z, g_red, diag_FtF, S) using explicit
  // Ceres Problem::Evaluate + dense Eigen Schur elimination on the exact same problem.
  auto check_parity = [](const Reconstruction& m, const std::array<Camera, 2>& initial,
                         const std::string& stage, const OptimizationOptions& opt, double radius,
                         const std::string& label, const std::vector<Eigen::Vector3d>* pt_shift) {
    const GpuBaDebugSnapshot gpu =
        InspectGpuBaNormalEquationsForTest(m, initial, stage, opt, radius, pt_shift);
    const GpuBaDebugSnapshot ref =
        InspectCeresNormalEquationsForTest(m, initial, stage, opt, radius, pt_shift);
    Require(gpu.eval_ok, label + ": GPU evaluation must succeed");
    Require(ref.eval_ok, label + ": Ceres evaluation must succeed");
    Require(gpu.f_dim == ref.f_dim && gpu.f_dim > 0, label + ": f_dim mismatch");
    const double cost_rel =
        std::abs(gpu.cost - ref.cost) / std::max(1.0, std::abs(ref.cost));
    Require(cost_rel < 1e-11, label + ": cost mismatch rel=" + std::to_string(cost_rel));
    const double gz_rel =
        (gpu.g_z - ref.g_z).norm() / std::max(1.0, ref.g_z.norm());
    Require(gz_rel < 1e-10, label + ": g_z mismatch rel=" + std::to_string(gz_rel));
    const double gred_rel =
        (gpu.g_red - ref.g_red).norm() / std::max(1.0, ref.g_red.norm());
    Require(gred_rel < 1e-10, label + ": g_red mismatch rel=" + std::to_string(gred_rel));
    const double diag_rel =
        (gpu.diag_FtF - ref.diag_FtF).norm() / std::max(1.0, ref.diag_FtF.norm());
    Require(diag_rel < 1e-10, label + ": diag_FtF mismatch rel=" + std::to_string(diag_rel));
    const double s_rel = (gpu.S - ref.S).norm() / std::max(1.0, ref.S.norm());
    Require(s_rel < 1e-10, label + ": S Frobenius mismatch rel=" + std::to_string(s_rel));
    const double s_max = (gpu.S - ref.S).cwiseAbs().maxCoeff() /
                         std::max(1.0, ref.S.cwiseAbs().maxCoeff());
    Require(s_max < 1e-10, label + ": S max entry mismatch rel=" + std::to_string(s_max));
  };

  // Case 1: 6D global-shutter non-metric (gauge_image=0 constant -> f_blk=-1), fixed_points,
  // multi-plane point (2 planes on pt 1), optical-axis observations (r==0 and r==1e-12),
  // active Depth<7> (via pt_shift pushing pt 2 close to camera), prior-only coupled pair (3,5).
  {
    Reconstruction m;
    m.cameras = {cam0, cam1};
    m.gauge_image = 0;
    m.scale_image = 1;
    m.gauge_baseline = 0.5;
    m.images.resize(8);
    for (uint32_t i = 0; i < 8; ++i) {
      m.images[i].camera = i % 2;
      m.images[i].registered = true;
      const Eigen::Vector3d center(0.45 * double(i / 2), 0.12 * double(i % 2), 0.05 * double(i));
      const Eigen::Quaterniond q(
          Eigen::AngleAxisd(0.06 * double(i / 2) - 0.02 * double(i % 2),
                            Eigen::Vector3d(0.2, 1.0, -0.1).normalized()));
      m.images[i].pose.Set(q, -(q * center));
    }
    auto add_pt = [&](const Eigen::Vector3d& xyz, const std::vector<uint32_t>& imgs,
                      const Eigen::Vector2d& noise = {0.0, 0.0}) {
      ModelPoint pt;
      pt.xyz = xyz;
      const uint64_t pid = m.points.size();
      for (size_t k = 0; k < imgs.size(); ++k) {
        const uint32_t id = imgs[k];
        const Eigen::Vector3d v = m.images[id].pose.Apply(xyz);
        const Eigen::Vector2d px =
            m.cameras[m.images[id].camera].Project(v) + noise * double((k % 2) ? 1.0 : -1.0);
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(pid);
        pt.track.push_back({id, fid});
      }
      m.points.push_back(std::move(pt));
    };
    // pt 0: fixed point, Huber outlier noise > 2 px
    add_pt({0.25, -0.15, 4.2}, {0, 1, 2, 3}, {3.5, -2.0});
    // pt 1: variable point with 2 PlaneConstraints (Review Focus #2)
    add_pt({-0.2, 0.3, 5.1}, {0, 1, 2, 3}, {0.8, 0.5});
    // pt 2: will be shifted to trigger active Depth<7> barrier (depth_min ~ 0.30)
    add_pt({0.1, 0.05, 6.0}, {1, 2, 3}, {1.2, -0.7});
    // pt 3 & 4: exact optical-axis r == 0 and r == 1e-12 in image 0 (Review Focus #2)
    const Eigen::Vector3d axis0 = m.images[0].pose.Rotation().conjugate() *
                                  (Eigen::Vector3d(0.0, 0.0, 4.0) - m.images[0].pose.Translation());
    const Eigen::Vector3d axis1 =
        m.images[0].pose.Rotation().conjugate() *
        (Eigen::Vector3d(1e-12, 0.0, 4.5) - m.images[0].pose.Translation());
    add_pt(axis0, {0, 2, 3}, {0.3, -0.4});
    add_pt(axis1, {0, 1, 3}, {0.4, 0.2});
    // pt 5: images {4,5,6,7} disjoint from {0..3} -> pair (3,5) coupled ONLY by RelativePosition!
    add_pt({1.5, -0.2, 4.8}, {4, 5, 6, 7}, {2.8, 1.1});

    OptimizationOptions opt;
    opt.workers = 2;
    opt.fixed_points.insert(0);
    opt.frames = {{0, 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()},
                  {2, 3, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()},
                  {4, 5, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()},
                  {6, 7, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()}};
    opt.relative_positions = {{3, 5, Eigen::Vector3d(0.55, 0.02, 0.1), 0.02}};
    opt.body_relative_positions = {{1, 3, Eigen::Vector3d(0.42, 0.03, -0.02), 0.02}};
    opt.relative_rotations = {{0, 2, Eigen::Quaterniond::Identity(), 0.01}};
    opt.planes = {{1, Eigen::Vector3d(-0.2, 0.3, 5.14), Eigen::Vector3d(0, 0, 1), 0.01},
                  {1, Eigen::Vector3d(-0.23, 0.3, 5.1), Eigen::Vector3d(1, 0, 0), 0.02}};

    // Shift pt 2 so z_cam in images 1,2,3 drops below depth_min (~0.29) while staying > 0.1 > 1e-6.
    std::vector<Eigen::Vector3d> shifted_pts(m.points.size());
    for (size_t i = 0; i < m.points.size(); ++i)
      shifted_pts[i] = m.points[i].xyz;
    const Eigen::Vector3d p_near =
        m.images[3].pose.Rotation().conjugate() *
        (Eigen::Vector3d(0.01, -0.01, 0.12) - m.images[3].pose.Translation());
    shifted_pts[2] = p_near;

    for (const std::string& st : {"fixed", "focal", "radial", "principal"}) {
      check_parity(m, {cam0, cam1}, st, opt, 1e4, "6D_" + st + "_r1e4", &shifted_pts);
      check_parity(m, {cam0, cam1}, st, opt, 10.0, "6D_" + st + "_r10", &shifted_pts);
    }
  }

  // Case 2: 12D rolling-shutter with 48 images spanning Bucket 0 (k=3), Bucket 1 (k=16),
  // Bucket 2 (k=45), mixed v_var (12D vs 9D), fixed_rig_and_readout false & true, active Depth<13>,
  // PlaneCost, RigLink, RigShutterRotation, ImuShutterRotation, EqualReadoutDuration,
  // ShutterVelocityPriorCost, KinematicTrapezoidCost, KinematicJerkCost.
  {
    constexpr uint32_t kN = 48;
    Reconstruction m;
    m.cameras = {cam0, cam1};
    m.images.resize(kN);
    ShutterMotion motion;
    motion.axis = 0;
    motion.readout = {0.024, -0.022};
    motion.rotation.resize(kN);
    motion.velocity.resize(kN);
    std::vector<Eigen::Vector3d> nav(kN);
    std::vector<Eigen::Vector3d> imu_omega(kN);
    for (uint32_t i = 0; i < kN; ++i) {
      m.images[i].camera = i % 2;
      m.images[i].registered = true;
      nav[i] = Eigen::Vector3d(0.06 * double(i / 2), 0.11 * double(i % 2), 0.01 * std::sin(double(i)));
      const Eigen::Quaterniond q(
          Eigen::AngleAxisd(0.015 * std::cos(0.2 * double(i)),
                            Eigen::Vector3d(0.3, 1.0, 0.2).normalized()));
      m.images[i].pose.Set(q, -(q * nav[i]));
      motion.rotation[i] = Eigen::Vector3d(0.008 * std::sin(double(i)), -0.006, 0.004);
      motion.velocity[i] = Eigen::Vector3d(0.55, -0.05 * double(i % 3), 0.12);
      imu_omega[i] = Eigen::Vector3d(0.25, -0.18, 0.10);
    }
    auto add_shutter_pt = [&](const Eigen::Vector3d& xyz, uint32_t start_img, uint32_t count,
                              const Eigen::Vector2d& noise) {
      ModelPoint pt;
      pt.xyz = xyz;
      const uint64_t pid = m.points.size();
      for (uint32_t k = 0; k < count; ++k) {
        const uint32_t id = start_img + k;
        const auto& c = m.cameras[m.images[id].camera];
        const Eigen::Vector3d v_ref = m.images[id].pose.Apply(xyz);
        Eigen::Vector2d px = c.Project(v_ref);
        const double s = motion.Fraction(c, px);
        const Eigen::Vector3d v_exp = motion.Apply(id, m.images[id].camera, s, v_ref);
        px = c.Project(v_exp) + noise * double((k % 2) ? 1.0 : -1.0);
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(pid);
        pt.track.push_back({id, fid});
      }
      m.points.push_back(std::move(pt));
    };
    add_shutter_pt({0.3, 0.1, 4.5}, 0, 3, {0.6, -0.9});      // Bucket 0 (k=3)
    add_shutter_pt({0.6, -0.25, 5.2}, 2, 16, {3.1, 1.4});    // Bucket 1 (k=16, Huber active)
    add_shutter_pt({0.9, 0.15, 7.5}, 0, 45, {1.2, -2.5});    // Bucket 2 (k=45, Huber active)
    add_shutter_pt({1.2, -0.1, 6.8}, 40, 8, {0.5, 0.4});     // Bucket 0 covering tail imgs 45..47

    OptimizationOptions opt;
    opt.workers = 2;
    opt.navigation = nav;
    opt.shutter = &motion;
    opt.imu_omega = imu_omega;
    opt.planes = {{0, Eigen::Vector3d(0.3, 0.1, 4.53), Eigen::Vector3d(0, 0, 1), 0.012},
                  {2, Eigen::Vector3d(0.9, 0.18, 7.5), Eigen::Vector3d(0, 1, 0), 0.015}};
    for (uint32_t i = 0; i + 1 < kN; i += 2)
      opt.frames.push_back(
          {i, i + 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    // Constrain velocities on 0..45 -> images 46, 47 stay 9D tangent!
    for (uint32_t i = 0; i < kN - 2; ++i)
      opt.shutter_velocities.push_back({i, Eigen::Vector3d(0.5, 0.0, 0.1), 0.035});
    for (uint32_t i = 0; i + 2 < kN - 2; i += 2)
      opt.kinematic_pairs.push_back({i, i + 2, 0.5});

    // Shift pt 0 closer to trigger active Depth<13> (pt 0 has a plane -> need_depth_guard == true)
    std::vector<Eigen::Vector3d> shifted_pts(m.points.size());
    for (size_t i = 0; i < m.points.size(); ++i)
      shifted_pts[i] = m.points[i].xyz;
    shifted_pts[0] = m.images[0].pose.Rotation().conjugate() *
                     (Eigen::Vector3d(0.02, 0.01, 0.12) - m.images[0].pose.Translation());

    check_parity(m, {cam0, cam1}, "principal", opt, 1e4, "12D_principal_r1e4", &shifted_pts);
    check_parity(m, {cam0, cam1}, "fixed", opt, 25.0, "12D_fixed_r25", &shifted_pts);
    opt.fixed_rig_and_readout = true;
    check_parity(m, {cam0, cam1}, "principal", opt, 1e4, "12D_fixedRigReadout", &shifted_pts);

    // Non-metric rolling shutter (Review Focus #1): gauge_image=0 has fixed_pose=true,
    // exercising image tangent dims 6 (fixed_pose + v_var), 3 (fixed_pose + !v_var), and
    // 0 (fixed_pose + fixed_rig_and_readout -> img_f_blk == -1 && cam_f_blk == -1!).
    {
      OptimizationOptions opt_nm = opt;
      opt_nm.navigation.clear();
      opt_nm.fixed_rig_and_readout = false;
      m.gauge_image = 0;
      m.scale_image = 1;
      m.gauge_baseline = (nav[1] - nav[0]).norm();
      // 6D on image 0 (v_var=true), 12D on 1..45, 9D on 46..47
      check_parity(m, {cam0, cam1}, "principal", opt_nm, 1e4, "Shutter_NonMetric_6D_Gauge",
                   &shifted_pts);
      // Remove velocity prior on image 0 -> 3D on image 0 (fixed_pose + !v_var)
      opt_nm.shutter_velocities.erase(opt_nm.shutter_velocities.begin());
      opt_nm.kinematic_pairs.erase(opt_nm.kinematic_pairs.begin());
      check_parity(m, {cam0, cam1}, "fixed", opt_nm, 50.0, "Shutter_NonMetric_3D_Gauge",
                   &shifted_pts);
      // fixed_rig_and_readout=true -> 0D on image 0 (f_blk==-1) AND 0D on cameras (f_blk==-1)!
      opt_nm.fixed_rig_and_readout = true;
      check_parity(m, {cam0, cam1}, "principal", opt_nm, 1e4, "Shutter_NonMetric_0D_Gauge",
                   &shifted_pts);
    }

    // Duplicate image observation within a single track must throw cleanly at pack time!
    {
      Reconstruction dup = m;
      const uint32_t img0 = dup.points[0].track[0].image;
      const uint32_t fid_extra = uint32_t(dup.images[img0].pixels.size());
      dup.images[img0].pixels.push_back(dup.images[img0].pixels[dup.points[0].track[0].feature]);
      dup.images[img0].points.push_back(0);
      dup.points[0].track.push_back({img0, fid_extra});
      bool threw = false;
      try {
        (void)PackGpuBaProblem(dup, {cam0, cam1}, "principal", opt);
      } catch (const std::exception&) {
        threw = true;
      }
      Require(threw, "PackGpuBaProblem must reject duplicate image observations in one track");
    }
  }
}

void TestGpuBaSpMvSolversAndBackSubstituteParity() {
  Camera cam0;
  cam0.width = 3000;
  cam0.height = 4000;
  cam0.params = {970.0, 970.0, 1500.0, 2000.0, -0.03, 0.002, -0.001, 0.0002};
  Camera cam1 = cam0;
  cam1.params[0] = 965.0;
  cam1.params[1] = 965.0;
  cam1.params[2] = 1492.0;
  cam1.params[3] = 2010.0;

  auto run_solver_suite = [&](const Reconstruction& m, const std::array<Camera, 2>& init_cams,
                              const std::string& stage, const OptimizationOptions& opt,
                              double radius, bool test_non_spd, const std::string& label) {
    const GpuBaSolverTestReport rep =
        InspectGpuBaSolversForTest(m, init_cams, stage, opt, radius, 500, 1e-10, 3, test_non_spd);
    Require(rep.ok, label + ": solver test setup must succeed");

    // 1. SymmetricBlockCsrSpMv parity against dense S * x (< 1e-12)
    const Eigen::VectorXd y_ref = rep.S * rep.spmv_x;
    const double spmv_rel = (rep.spmv_y - y_ref).norm() / std::max(1.0, y_ref.norm());
    Require(spmv_rel < 1e-12, label + ": SpMV mismatch rel=" + std::to_string(spmv_rel));

    // 2. Dense Cholesky FP64 residual (< 1e-11)
    Require(rep.dense_status == GpuBaLinearStatus::Success,
            label + ": Dense Cholesky must succeed");
    const double dense_res =
        (rep.S * rep.dz_dense + rep.g_red).norm() / std::max(1.0, rep.g_red.norm());
    Require(dense_res < 1e-11, label + ": Dense Cholesky residual=" + std::to_string(dense_res));

    // 3. BCJ-PCG parity against Dense Cholesky (< 1e-8) & S*dz exactness (< 1e-12)
    Require(rep.pcg_status == GpuBaLinearStatus::Success, label + ": BCJ-PCG must converge");
    const double pcg_diff =
        (rep.dz_pcg - rep.dz_dense).norm() / std::max(1.0, rep.dz_dense.norm());
    Require(pcg_diff < 1e-8, label + ": BCJ-PCG vs Dense diff=" + std::to_string(pcg_diff));
    const Eigen::VectorXd s_dz_pcg_ref = rep.S * rep.dz_pcg;
    const double s_dz_pcg_rel =
        (rep.s_dz_pcg - s_dz_pcg_ref).norm() / std::max(1.0, s_dz_pcg_ref.norm());
    Require(s_dz_pcg_rel < 1e-12,
            label + ": PCG S*dz mismatch=" + std::to_string(s_dz_pcg_rel));

    // 4. Forced max_iters=3 inexact PCG returns NoConvergence with usable dz & exact S*dz
    Require(rep.pcg_inexact_status == GpuBaLinearStatus::NoConvergence ||
                rep.pcg_inexact_status == GpuBaLinearStatus::Success,
            label + ": 3-iter PCG must return usable status");
    Require(rep.pcg_inexact_iters <= 3 && rep.dz_inexact.allFinite() &&
                rep.dz_inexact.norm() > 0.0,
            label + ": 3-iter PCG must return finite non-zero dz");
    const Eigen::VectorXd s_dz_inexact_ref = rep.S * rep.dz_inexact;
    const double s_dz_inexact_rel =
        (rep.s_dz_inexact - s_dz_inexact_ref).norm() / std::max(1.0, s_dz_inexact_ref.norm());
    Require(s_dz_inexact_rel < 1e-12,
            label + ": Inexact PCG S*dz mismatch=" + std::to_string(s_dz_inexact_rel));

    // 5. Forced non-SPD Cholesky must cleanly report NumericalFailure without throwing
    if (test_non_spd) {
      Require(rep.non_spd_dense_status == GpuBaLinearStatus::NumericalFailure,
              label + ": non-SPD Cholesky must return NumericalFailure");
    }

    // 6. BackSubstitute dy & exact algebraic model_cost_change parity vs Ceres for BOTH exact
    //    Dense dz AND inexact 3-iter PCG dz (< 1e-10 relative error)!
    const CeresBackSubReference ref_dense =
        ComputeCeresBackSubReferenceForTest(m, init_cams, stage, opt, radius, rep.dz_dense);
    Require(ref_dense.ok, label + ": Ceres Dense BackSub ref failed");
    const double dy_dense_rel =
        (rep.dy_dense - ref_dense.dy).norm() / std::max(1.0, ref_dense.dy.norm());
    Require(dy_dense_rel < 1e-10,
            label + ": Dense BackSub dy mismatch=" + std::to_string(dy_dense_rel));
    const double dm_dense_rel = std::abs(rep.dm_dense - ref_dense.model_cost_change) /
                                std::max(1.0, std::abs(ref_dense.model_cost_change));
    Require(dm_dense_rel < 1e-10,
            label + ": Dense model_cost_change mismatch=" + std::to_string(dm_dense_rel));
    Require(rep.dm_dense > 0.0, label + ": Dense model_cost_change must be positive");

    const CeresBackSubReference ref_inexact =
        ComputeCeresBackSubReferenceForTest(m, init_cams, stage, opt, radius, rep.dz_inexact);
    Require(ref_inexact.ok, label + ": Ceres Inexact BackSub ref failed");
    const double dy_inexact_rel =
        (rep.dy_inexact - ref_inexact.dy).norm() / std::max(1.0, ref_inexact.dy.norm());
    Require(dy_inexact_rel < 1e-10,
            label + ": Inexact BackSub dy mismatch=" + std::to_string(dy_inexact_rel));
    const double dm_inexact_rel = std::abs(rep.dm_inexact - ref_inexact.model_cost_change) /
                                  std::max(1.0, std::abs(ref_inexact.model_cost_change));
    Require(dm_inexact_rel < 1e-10,
            label + ": Inexact model_cost_change mismatch=" + std::to_string(dm_inexact_rel));
    Require(rep.dm_inexact > 0.0, label + ": Inexact model_cost_change must be positive");
  };

  // Case A: 6D 40-image scene (N = 256) with rig, non-metric gauge constant block, planes, fixed pt
  {
    constexpr uint32_t kN = 40;
    Reconstruction m;
    m.cameras = {cam0, cam1};
    m.gauge_image = 0;
    m.scale_image = 1;
    m.gauge_baseline = 0.12;
    m.images.resize(kN);
    for (uint32_t i = 0; i < kN; ++i) {
      m.images[i].camera = i % 2;
      m.images[i].registered = true;
      const Eigen::Vector3d center(0.15 * double(i / 2), 0.12 * double(i % 2),
                                   0.03 * std::sin(0.3 * double(i)));
      const Eigen::Quaterniond q(
          Eigen::AngleAxisd(0.02 * std::sin(0.25 * double(i)),
                            Eigen::Vector3d(0.2, 1.0, -0.1).normalized()));
      m.images[i].pose.Set(q, -(q * center));
    }
    std::mt19937 rng(20261225);
    std::uniform_real_distribution<double> ux(-0.5, 3.5), uy(-1.2, 1.2), uz(3.5, 8.0),
        noise(-2.4, 2.4);
    for (int pi = 0; pi < 80; ++pi) {
      ModelPoint pt;
      pt.xyz = Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
      const uint32_t start = uint32_t((pi * 2) % (kN - 8));
      const uint32_t len = (pi % 7 == 0) ? 16 : 6;
      const uint32_t end = std::min(kN, start + len);
      for (uint32_t id = start; id < end; ++id) {
        const Eigen::Vector3d v = m.images[id].pose.Apply(pt.xyz);
        if (v.z() <= 0.5)
          continue;
        const Eigen::Vector2d px =
            m.cameras[m.images[id].camera].Project(v) + Eigen::Vector2d(noise(rng), noise(rng));
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(uint64_t(pi));
        pt.track.push_back({id, fid});
      }
      m.points.push_back(std::move(pt));
    }
    OptimizationOptions opt;
    opt.workers = 2;
    opt.fixed_points.insert(0);
    for (uint32_t i = 0; i + 1 < kN; i += 2)
      opt.frames.push_back(
          {i, i + 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    opt.planes.push_back({1, m.points[1].xyz + Eigen::Vector3d(0, 0, 0.04),
                          Eigen::Vector3d(0, 0, 1), 0.015});
    run_solver_suite(m, {cam0, cam1}, "principal", opt, 1e3, true, "6D_40img_principal");
    run_solver_suite(m, {cam0, cam1}, "fixed", opt, 50.0, false, "6D_40img_fixed");
  }

  // Case B: 12D 80-image rolling-shutter scene (N ~ 980) with mixed 12D/9D blocks, Bucket 0/1/2,
  // global border (cameras + rig), and all shutter priors.
  {
    constexpr uint32_t kN = 80;
    Reconstruction m;
    m.cameras = {cam0, cam1};
    m.images.resize(kN);
    ShutterMotion motion;
    motion.axis = 0;
    motion.readout = {0.021, -0.019};
    motion.rotation.resize(kN);
    motion.velocity.resize(kN);
    std::vector<Eigen::Vector3d> nav(kN), imu_omega(kN);
    for (uint32_t i = 0; i < kN; ++i) {
      m.images[i].camera = i % 2;
      m.images[i].registered = true;
      nav[i] = Eigen::Vector3d(0.08 * double(i / 2), 0.12 * double(i % 2),
                               0.02 * std::cos(0.15 * double(i)));
      const Eigen::Quaterniond q(
          Eigen::AngleAxisd(0.015 * std::sin(0.2 * double(i)),
                            Eigen::Vector3d(0.3, 1.0, 0.1).normalized()));
      m.images[i].pose.Set(q, -(q * nav[i]));
      motion.rotation[i] = Eigen::Vector3d(0.006 * std::sin(double(i)), -0.005, 0.003);
      motion.velocity[i] = Eigen::Vector3d(0.45, -0.04, 0.08);
      imu_omega[i] = Eigen::Vector3d(0.22, -0.15, 0.09);
    }
    std::mt19937 rng(20261226);
    std::uniform_real_distribution<double> ux(-0.5, 3.8), uy(-1.1, 1.1), uz(4.0, 9.0),
        noise(-2.5, 2.5);
    for (int pi = 0; pi < 90; ++pi) {
      ModelPoint pt;
      pt.xyz = Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
      const uint32_t len = (pi < 3) ? 44 : ((pi % 5 == 0) ? 16 : 6);
      const uint32_t start = (pi < 3) ? uint32_t(pi * 8) : uint32_t((pi * 3) % (kN - len));
      for (uint32_t id = start; id < start + len; ++id) {
        const auto& c = m.cameras[m.images[id].camera];
        const Eigen::Vector3d v_ref = m.images[id].pose.Apply(pt.xyz);
        Eigen::Vector2d px = c.Project(v_ref);
        const double s = motion.Fraction(c, px);
        const Eigen::Vector3d v_exp = motion.Apply(id, m.images[id].camera, s, v_ref);
        if (v_exp.z() <= 0.5)
          continue;
        px = c.Project(v_exp) + Eigen::Vector2d(noise(rng), noise(rng));
        const uint32_t fid = uint32_t(m.images[id].pixels.size());
        m.images[id].pixels.push_back(px);
        m.images[id].points.push_back(uint64_t(pi));
        pt.track.push_back({id, fid});
      }
      m.points.push_back(std::move(pt));
    }
    OptimizationOptions opt;
    opt.workers = 2;
    opt.navigation = nav;
    opt.shutter = &motion;
    opt.imu_omega = imu_omega;
    opt.fixed_points.insert(10);
    for (uint32_t i = 0; i + 1 < kN; i += 2)
      opt.frames.push_back(
          {i, i + 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    // Images 76..79 stay 9D tangent -> mixed 12D/9D/9D/6D block sizes!
    for (uint32_t i = 0; i < kN - 4; ++i)
      opt.shutter_velocities.push_back({i, Eigen::Vector3d(0.42, -0.02, 0.06), 0.035});
    for (uint32_t i = 0; i + 2 < kN - 4; i += 2)
      opt.kinematic_pairs.push_back({i, i + 2, 0.5});
    opt.planes.push_back({0, m.points[0].xyz + Eigen::Vector3d(0, 0.03, 0),
                          Eigen::Vector3d(0, 1, 0), 0.015});
    run_solver_suite(m, {cam0, cam1}, "principal", opt, 200.0, true, "12D_80img_principal");

    // Non-metric shutter BackSub & solver parity with fixed_pose 0D gauge image (img_f_blk==-1
    // && cam_f_blk==-1) and mixed 12D/9D/0D blocks (Review Focus #1).
    OptimizationOptions opt_nm = opt;
    opt_nm.navigation.clear();
    opt_nm.fixed_rig_and_readout = true;
    m.gauge_image = 0;
    m.scale_image = 1;
    m.gauge_baseline = (nav[1] - nav[0]).norm();
    run_solver_suite(m, {cam0, cam1}, "principal", opt_nm, 200.0, false,
                     "12D_80img_nonMetric0DGauge");
  }
}

void TestGpuBaEndToEndConvergenceBoundsAndFallback() {
  Camera cam0;
  cam0.width = 3000;
  cam0.height = 4000;
  cam0.params = {970.0, 970.0, 1500.0, 2000.0, -0.03, 0.002, -0.001, 0.0002};
  Camera cam1 = cam0;
  cam1.params[0] = 965.0;
  cam1.params[1] = 965.0;
  cam1.params[2] = 1492.0;
  cam1.params[3] = 2010.0;

  // Helper: build a clean 6D metric scene with rig, planes, fixed_points, perturbed poses/points/cams.
  auto make_6d_scene = [&](uint32_t num_imgs, int num_pts, uint32_t seed, Reconstruction& gt_out,
                           Reconstruction& pert_out, OptimizationOptions& opt_out) {
    gt_out = Reconstruction{};
    gt_out.cameras = {cam0, cam1};
    gt_out.gauge_image = 0;
    gt_out.scale_image = 1;
    gt_out.gauge_baseline = 0.12;
    gt_out.images.resize(num_imgs);
    std::vector<Eigen::Vector3d> nav(num_imgs);
    for (uint32_t i = 0; i < num_imgs; ++i) {
      gt_out.images[i].camera = i % 2;
      gt_out.images[i].registered = true;
      nav[i] = Eigen::Vector3d(0.22 * double(i / 2), 0.12 * double(i % 2),
                               0.04 * std::sin(0.25 * double(i)));
      const Eigen::Quaterniond q(
          Eigen::AngleAxisd(0.03 * std::sin(0.2 * double(i)),
                            Eigen::Vector3d(0.2, 1.0, -0.1).normalized()));
      gt_out.images[i].pose.Set(q, -(q * nav[i]));
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u_ang_x(-1.1, 1.1), u_ang_y(-1.1, 1.1), uz(1.8, 6.5),
        pix_n(-0.15, 0.15);
    for (int pi = 0; pi < num_pts; ++pi) {
      const double z = uz(rng);
      const double cx_mid = 0.11 * double(num_imgs / 2);
      ModelPoint pt;
      pt.xyz = Eigen::Vector3d(cx_mid + z * std::tan(u_ang_x(rng)), z * std::tan(u_ang_y(rng)), z);
      const uint32_t len = std::min<uint32_t>(num_imgs, 8);
      const uint32_t start = uint32_t((pi * 2) % std::max<uint32_t>(1, num_imgs - len + 1));
      for (uint32_t id = start; id < start + len; ++id) {
        const Eigen::Vector3d v = gt_out.images[id].pose.Apply(pt.xyz);
        if (v.z() <= 0.4)
          continue;
        const Eigen::Vector2d px =
            gt_out.cameras[gt_out.images[id].camera].Project(v) +
            Eigen::Vector2d(pix_n(rng), pix_n(rng));
        if (px.x() < 20 || px.x() > cam0.width - 20 || px.y() < 20 || px.y() > cam0.height - 20)
          continue;
        const uint32_t fid = uint32_t(gt_out.images[id].pixels.size());
        gt_out.images[id].pixels.push_back(px);
        gt_out.images[id].points.push_back(uint64_t(gt_out.points.size()));
        pt.track.push_back({id, fid});
      }
      if (pt.track.size() >= 2)
        gt_out.points.push_back(std::move(pt));
    }

    pert_out = gt_out;
    std::normal_distribution<double> p_rot(0.0, 0.004), p_tr(0.0, 0.015), p_pt(0.0, 0.02);
    for (uint32_t i = 0; i < num_imgs; ++i) {
      const Eigen::Vector3d dr(p_rot(rng), p_rot(rng), p_rot(rng));
      const Eigen::Quaterniond dq(Eigen::AngleAxisd(dr.norm(), dr.norm() > 1e-12 ? dr.normalized()
                                                                                 : Eigen::Vector3d::UnitX()));
      const Eigen::Quaterniond q = (dq * gt_out.images[i].pose.Rotation()).normalized();
      const Eigen::Vector3d c = gt_out.images[i].pose.Center() +
                                Eigen::Vector3d(p_tr(rng), p_tr(rng), p_tr(rng));
      pert_out.images[i].pose.Set(q, -(q * c));
    }
    for (size_t pi = 1; pi < pert_out.points.size(); ++pi)
      pert_out.points[pi].xyz += Eigen::Vector3d(p_pt(rng), p_pt(rng), p_pt(rng));
    pert_out.cameras[0].params[0] += 3.0;
    pert_out.cameras[1].params[1] -= 2.5;

    opt_out = OptimizationOptions{};
    opt_out.workers = 2;
    opt_out.iterations = 60;
    opt_out.function_tolerance = 1e-9;
    opt_out.navigation = nav;
    opt_out.fixed_points.insert(0);
    for (uint32_t i = 0; i + 1 < num_imgs; i += 2)
      opt_out.frames.push_back(
          {i, i + 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    if (pert_out.points.size() > 5) {
      opt_out.planes.push_back({2, gt_out.points[2].xyz, Eigen::Vector3d(0, 0, 1), 0.02});
      opt_out.planes.push_back({3, gt_out.points[3].xyz, Eigen::Vector3d(0, 1, 0), 0.02});
    }
  };

  // 1. 6D end-to-end parity: Ceres vs GPU Path 1 (Dense) & Path 2 (Iterative)
  {
    Reconstruction gt, pert;
    OptimizationOptions opt;
    make_6d_scene(16, 320, 20261231, gt, pert, opt);

    Reconstruction m_ceres = pert;
    const Json rep_ceres = Optimize(m_ceres, {cam0, cam1}, "principal", opt);
    Require(rep_ceres.at("converged").get<bool>(), "6D Ceres reference must converge");
    Require(!rep_ceres.contains("mixed_precision") &&
                !rep_ceres.contains("mixed_precision_fallback"),
            "Retired mixed_precision keys must be removed from Ceres report");

    for (const bool dense_path : {true, false}) {
      Reconstruction m_gpu = pert;
      GpuBaTestHooks hooks;
      hooks.force_dense_max_cols = dense_path ? 10000 : 0;
      const auto rep_opt = TryOptimizeGpuSchur(m_gpu, {cam0, cam1}, "principal", opt, &hooks);
      Require(rep_opt.has_value(), "6D GPU BA must run");
      const Json& rep = *rep_opt;
      const std::string tag = dense_path ? "6D_Dense" : "6D_Iter";
      Require(rep.at("solver").get<std::string>() ==
                  (dense_path ? "GPU_DENSE_SCHUR" : "GPU_ITERATIVE_SCHUR"),
              tag + ": unexpected solver name");
      Require(rep.at("converged").get<bool>(), tag + ": must converge");
      Require(!rep.at("cg_truncated_termination").get<bool>(), tag + ": must not truncate CG");
      Require(!rep.contains("mixed_precision") && !rep.contains("mixed_precision_fallback"),
              tag + ": retired keys must be absent");
      Require(rep.at("timing").contains("gpu_elim_seconds") &&
                  rep.at("timing").contains("prior_seconds") &&
                  rep.at("timing").contains("backsub_seconds") &&
                  rep.at("timing").contains("s_upper_mb"),
              tag + ": missing GPU sub-timings");

      const double c_ref = rep_ceres.at("final_cost").get<double>();
      const double c_gpu = rep.at("final_cost").get<double>();
      const double c_rel = std::abs(c_gpu - c_ref) / std::max(1.0, std::abs(c_ref));
      Require(c_rel < 1e-5, tag + ": final_cost diff rel=" + std::to_string(c_rel));
      double max_center_diff = 0.0;
      for (size_t i = 0; i < m_gpu.images.size(); ++i)
        max_center_diff =
            std::max(max_center_diff, (m_gpu.images[i].pose.Center() - m_ceres.images[i].pose.Center()).norm());
      Require(max_center_diff < 1e-4,
              tag + ": max camera center diff=" + std::to_string(max_center_diff));
      double max_cam_diff = 0.0;
      for (int c = 0; c < 2; ++c)
        for (int k = 0; k < 8; ++k)
          max_cam_diff =
              std::max(max_cam_diff,
                       std::abs(m_gpu.cameras[c].params[k] - m_ceres.cameras[c].params[k]) /
                           std::max(1.0, std::abs(m_ceres.cameras[c].params[k])));
      Require(max_cam_diff < 1e-3, tag + ": max intrinsics diff=" + std::to_string(max_cam_diff));
    }

    // 4. Path 1 forced Cholesky FAILURE -> Path 2 recovery (Review Focus #5)
    {
      Reconstruction m_rec = pert;
      GpuBaTestHooks hooks;
      hooks.force_dense_max_cols = 10000;
      hooks.force_dense_cholesky_failure = true;
      const auto rep_opt = TryOptimizeGpuSchur(m_rec, {cam0, cam1}, "principal", opt, &hooks);
      Require(rep_opt.has_value(), "Path 1->2 recovery must return report");
      const Json& rep = *rep_opt;
      Require(rep.at("cuda_fallback_iterative").get<bool>(),
              "Recovery must set cuda_fallback_iterative=true");
      Require(rep.at("solver").get<std::string>() == "GPU_ITERATIVE_SCHUR",
              "Recovery solver must be GPU_ITERATIVE_SCHUR");
      Require(rep.at("converged").get<bool>(), "Recovery must converge");
      const double c_ref = rep_ceres.at("final_cost").get<double>();
      const double c_rec = rep.at("final_cost").get<double>();
      const double c_rel = std::abs(c_rec - c_ref) / std::max(1.0, std::abs(c_ref));
      Require(c_rel < 1e-5, "Recovery final_cost diff rel=" + std::to_string(c_rel));
    }
  }

  // 2. 12D rolling-shutter end-to-end parity: Ceres vs GPU Path 1 & Path 2
  {
    constexpr uint32_t kN = 24;
    Reconstruction gt;
    gt.cameras = {cam0, cam1};
    gt.images.resize(kN);
    ShutterMotion gt_sh;
    gt_sh.axis = 0;
    gt_sh.readout = {0.022, 0.022};
    gt_sh.rotation.resize(kN);
    gt_sh.velocity.resize(kN);
    std::vector<Eigen::Vector3d> nav(kN), imu_omega(kN);
    const Eigen::Vector3d v_world_gt(1.2, 0.16, -0.08);
    const Eigen::Vector3d omega_world_gt(0.95, -0.75, 0.55);
    const double dt_step = 0.25;
    for (uint32_t i = 0; i < kN; ++i) {
      gt.images[i].camera = i % 2;
      gt.images[i].registered = true;
      nav[i] = v_world_gt * (dt_step * double(i / 2)) + Eigen::Vector3d(0.0, 0.12 * double(i % 2), 0.0);
      const Eigen::Quaterniond q(
          Eigen::AngleAxisd(0.03 * std::cos(0.3 * double(i / 2)),
                            Eigen::Vector3d(0.2, 1.0, 0.1).normalized()));
      gt.images[i].pose.Set(q, -(q * nav[i]));
      imu_omega[i] = q * omega_world_gt;
      gt_sh.rotation[i] = gt_sh.readout[i % 2] * imu_omega[i];
      gt_sh.velocity[i] = q * v_world_gt;
    }
    std::mt19937 rng(20261232);
    std::uniform_real_distribution<double> u_ang_x(-1.05, 1.05), u_ang_y(-1.05, 1.05), uz(1.8, 6.5),
        pix_n(-0.15, 0.15);
    for (int pi = 0; pi < 360; ++pi) {
      const double z = uz(rng);
      const uint32_t start = uint32_t((pi * 2) % (kN - 5));
      const Eigen::Vector3d mid_c = nav[start + 2];
      ModelPoint pt;
      pt.xyz = Eigen::Vector3d(mid_c.x() + z * std::tan(u_ang_x(rng)),
                               mid_c.y() + z * std::tan(u_ang_y(rng)), mid_c.z() + z);
      for (uint32_t id = start; id < start + 6; ++id) {
        const auto& c = gt.cameras[gt.images[id].camera];
        const Eigen::Vector3d v_ref = gt.images[id].pose.Apply(pt.xyz);
        if (v_ref.z() <= 0.4)
          continue;
        Eigen::Vector2d px = c.Project(v_ref);
        const double s = gt_sh.Fraction(c, px);
        const Eigen::Vector3d v_exp = gt_sh.Apply(id, gt.images[id].camera, s, v_ref);
        if (v_exp.z() <= 0.4)
          continue;
        px = c.Project(v_exp) + Eigen::Vector2d(pix_n(rng), pix_n(rng));
        if (px.x() < 20 || px.x() > cam0.width - 20 || px.y() < 20 || px.y() > cam0.height - 20)
          continue;
        const uint32_t fid = uint32_t(gt.images[id].pixels.size());
        gt.images[id].pixels.push_back(px);
        gt.images[id].points.push_back(uint64_t(gt.points.size()));
        pt.track.push_back({id, fid});
      }
      if (pt.track.size() >= 2)
        gt.points.push_back(std::move(pt));
    }

    Reconstruction pert = gt;
    ShutterMotion pert_sh = gt_sh;
    pert_sh.readout = {0.016, 0.015};
    std::normal_distribution<double> pr(0.0, 0.003), pt_n(0.0, 0.012);
    for (uint32_t i = 0; i < kN; ++i) {
      pert_sh.rotation[i] += Eigen::Vector3d(0.002, -0.0015, 0.001);
      pert_sh.velocity[i] += Eigen::Vector3d(0.05, -0.03, 0.02);
      const Eigen::Vector3d dr(pr(rng), pr(rng), pr(rng));
      const Eigen::Quaterniond dq(Eigen::AngleAxisd(dr.norm(), dr.norm() > 1e-12 ? dr.normalized()
                                                                                 : Eigen::Vector3d::UnitX()));
      const Eigen::Quaterniond q = (dq * gt.images[i].pose.Rotation()).normalized();
      const Eigen::Vector3d c = gt.images[i].pose.Center() + Eigen::Vector3d(pt_n(rng), pt_n(rng), pt_n(rng));
      pert.images[i].pose.Set(q, -(q * c));
    }
    for (auto& pt : pert.points)
      pt.xyz += Eigen::Vector3d(pt_n(rng), pt_n(rng), pt_n(rng));

    OptimizationOptions base_opt;
    base_opt.workers = 2;
    base_opt.iterations = 80;
    base_opt.function_tolerance = 1e-9;
    base_opt.navigation = nav;
    base_opt.imu_omega = imu_omega;
    for (uint32_t i = 0; i + 1 < kN; i += 2)
      base_opt.frames.push_back(
          {i, i + 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    for (uint32_t i = 0; i < kN; ++i)
      base_opt.shutter_velocities.push_back({i, v_world_gt, 0.04});
    for (uint32_t i = 0; i + 2 < kN; i += 2)
      base_opt.kinematic_pairs.push_back({i, i + 2, dt_step});

    Reconstruction m_ceres = pert;
    ShutterMotion sh_ceres = pert_sh;
    OptimizationOptions opt_ceres = base_opt;
    opt_ceres.shutter = &sh_ceres;
    const Json rep_ceres = Optimize(m_ceres, {cam0, cam1}, "principal", opt_ceres);
    Require(rep_ceres.at("converged").get<bool>(), "12D Ceres reference must converge");

    for (const bool dense_path : {true, false}) {
      Reconstruction m_gpu = pert;
      ShutterMotion sh_gpu = pert_sh;
      OptimizationOptions opt_gpu = base_opt;
      opt_gpu.shutter = &sh_gpu;
      GpuBaTestHooks hooks;
      hooks.force_dense_max_cols = dense_path ? 10000 : 0;
      const auto rep_opt = TryOptimizeGpuSchur(m_gpu, {cam0, cam1}, "principal", opt_gpu, &hooks);
      Require(rep_opt.has_value(), "12D GPU BA must run");
      const Json& rep = *rep_opt;
      const std::string tag = dense_path ? "12D_Dense" : "12D_Iter";
      Require(rep.at("converged").get<bool>(), tag + ": must converge");
      const double c_ref = rep_ceres.at("final_cost").get<double>();
      const double c_gpu = rep.at("final_cost").get<double>();
      const double c_rel = std::abs(c_gpu - c_ref) / std::max(1.0, std::abs(c_ref));
      Require(c_rel < 1e-5, tag + ": final_cost diff rel=" + std::to_string(c_rel));
      for (int c = 0; c < 2; ++c)
        Require(std::abs(sh_gpu.readout[c] - sh_ceres.readout[c]) < 1e-5,
                tag + ": readout mismatch diff=" +
                    std::to_string(std::abs(sh_gpu.readout[c] - sh_ceres.readout[c])));
      double max_w = 0.0, max_v = 0.0;
      for (uint32_t i = 0; i < kN; ++i) {
        max_w = std::max(max_w, (sh_gpu.rotation[i] - sh_ceres.rotation[i]).norm());
        max_v = std::max(max_v, (sh_gpu.velocity[i] - sh_ceres.velocity[i]).norm());
      }
      Require(max_w < 1e-4, tag + ": shutter rotation diff=" + std::to_string(max_w));
      Require(max_v < 1e-3, tag + ": shutter velocity diff=" + std::to_string(max_v));
    }

    // 3. Active box bounds + out-of-bounds initial projection + near-zero depth step rejection
    //    (Review Focus #4)
    {
      Reconstruction m_bnd = pert;
      ShutterMotion sh_bnd = pert_sh;
      // Push initial readout and w OUTSIDE their box bounds!
      sh_bnd.readout = {0.068, -0.064};
      sh_bnd.rotation[0] = Eigen::Vector3d(0.31, -0.29, 0.24);
      sh_bnd.velocity[1] = Eigen::Vector3d(24.0, -22.0, 0.5);
      // Add a point very close to cameras 0 & 1 so aggressive steps can probe v.z <= 1e-6
      ModelPoint near_pt;
      near_pt.xyz = m_bnd.images[0].pose.Rotation().conjugate() *
                    (Eigen::Vector3d(0.01, 0.01, 0.04) - m_bnd.images[0].pose.Translation());
      if (m_bnd.images[1].pose.Apply(near_pt.xyz).z() > 0.005) {
        const uint64_t npid = m_bnd.points.size();
        for (uint32_t id : {0u, 1u}) {
          const Eigen::Vector2d px =
              m_bnd.cameras[m_bnd.images[id].camera].Project(m_bnd.images[id].pose.Apply(near_pt.xyz)) +
              Eigen::Vector2d(40.0, -35.0);
          const uint32_t fid = uint32_t(m_bnd.images[id].pixels.size());
          m_bnd.images[id].pixels.push_back(px);
          m_bnd.images[id].points.push_back(npid);
          near_pt.track.push_back({id, fid});
        }
        m_bnd.points.push_back(std::move(near_pt));
      }
      OptimizationOptions opt_bnd = base_opt;
      opt_bnd.shutter = &sh_bnd;
      GpuBaTestHooks hooks;
      hooks.force_dense_max_cols = 10000;
      const auto rep_opt = TryOptimizeGpuSchur(m_bnd, {cam0, cam1}, "principal", opt_bnd, &hooks);
      Require(rep_opt.has_value(), "Bounded GPU BA must run");
      const Json& rep = *rep_opt;
      Require(rep.at("final_cost").get<double>() < rep.at("initial_cost").get<double>(),
              "Bounded GPU BA must reduce cost");
      for (int c = 0; c < 2; ++c) {
        Require(sh_bnd.readout[c] >= -0.05 - 1e-12 && sh_bnd.readout[c] <= 0.05 + 1e-12,
                "Readout violated [-0.05, 0.05] box bound");
        const auto delta = (c == 0 ? cam0 : cam1).CalibrationBounds();
        for (int k = 0; k < 8; ++k) {
          const double init_v = (c == 0 ? cam0 : cam1).params[k];
          Require(m_bnd.cameras[c].params[k] >= init_v - delta[k] - 1e-12 &&
                      m_bnd.cameras[c].params[k] <= init_v + delta[k] + 1e-12,
                  "Camera intrinsics violated CalibrationBounds");
        }
      }
      for (uint32_t i = 0; i < kN; ++i) {
        for (int a = 0; a < 3; ++a) {
          Require(std::abs(sh_bnd.rotation[i][a]) <= ShutterRotationBound + 1e-12,
                  "Shutter rotation w violated box bound");
          Require(std::abs(sh_bnd.velocity[i][a]) <= 20.0 + 1e-12,
                  "Shutter velocity v violated box bound");
        }
      }
    }

    // 5. CG truncated termination diagnostic (Review Focus #5)
    {
      Reconstruction m_trunc = pert;
      for (auto& pt : m_trunc.points)
        pt.xyz += Eigen::Vector3d(0.45, -0.35, 0.3);
      ShutterMotion sh_trunc = pert_sh;
      OptimizationOptions opt_trunc = base_opt;
      opt_trunc.shutter = &sh_trunc;
      opt_trunc.function_tolerance = 0.99;  // triggers early function_tolerance on 1st 1-iter CG step
      GpuBaTestHooks hooks;
      hooks.force_dense_max_cols = 0;
      hooks.override_max_cg_iters = 1;
      const auto rep_opt =
          TryOptimizeGpuSchur(m_trunc, {cam0, cam1}, "principal", opt_trunc, &hooks);
      Require(rep_opt.has_value(), "CG truncation test must return report");
      Require(rep_opt->at("cg_truncated_termination").get<bool>(),
              "Expected cg_truncated_termination=true on 1-iter CG with huge gradient");
      Require(!rep_opt->at("converged").get<bool>(),
              "cg_truncated_termination must set converged=false");
    }
  }

  // 6. Large-scale Optimize() automatic dispatch (>= 64 images -> GPU_DENSE_SCHUR)
  {
    Reconstruction gt, pert;
    OptimizationOptions opt;
    make_6d_scene(68, 420, 20261233, gt, pert, opt);
    opt.iterations = 50;
    opt.function_tolerance = 0.0;
    const Json rep = Optimize(pert, {cam0, cam1}, "principal", opt);
    Require(rep.at("solver").get<std::string>() == "GPU_DENSE_SCHUR",
            "68-image Optimize() must dispatch to GPU_DENSE_SCHUR, got " +
                rep.at("solver").get<std::string>());
    Require(rep.at("converged").get<bool>(), "68-image GPU_DENSE_SCHUR must converge");
    Require(rep.at("final_cost").get<double>() < rep.at("initial_cost").get<double>(),
            "68-image GPU_DENSE_SCHUR must decrease cost");
    Require(!rep.contains("mixed_precision") && !rep.contains("mixed_precision_fallback"),
            "68-image report must not emit retired mixed_precision keys");
  }
}

}  // namespace
}  // namespace geosun

int main() {
  struct Case {
    const char* name;
    void (*fn)();
  };
  const std::vector<Case> cases = {
      {"CameraKB8_ProjectRayAndJacobian", geosun::TestCameraKB8ProjectRayAndJacobian},
      {"SO3_RodriguesAndLeftJacobian", geosun::TestSO3RodriguesAndLeftJacobian},
      {"ShutterMotion_RoundtripAndSyntheticBA", geosun::TestShutterMotionRoundtripAndSyntheticBA},
      {"RefineTrackPoint_DampingAndNearParallel", geosun::TestRefineTrackPointDampingAndNearParallel},
      {"RigExtrinsic_SyncAndAsyncWithOutliers", geosun::TestRigExtrinsicSyncAndAsyncWithOutliers},
      {"ShutterMotion_JsonRoundtrip", geosun::TestShutterMotionJsonRoundtrip},
      {"CoreImage_CodecJpegPng16BitRoundtrip", geosun::TestCoreImageCodecJpegPng16BitRoundtrip},
      {"CoreImageOps_ResizeMorphCcBoxSobelDistance",
       geosun::TestCoreImageOpsResizeMorphCcBoxSobelDistance},
      {"Solvers_LambdaTwistP3PAndRecoverPose", geosun::TestSolversLambdaTwistP3PAndRecoverPose},
      {"CorePlatform_PathContainsAndSrgbToLin", geosun::TestCorePlatformPathContainsAndSrgbToLin},
      {"GpuDevice_BufferStreamCopyRoundtrip", geosun::TestGpuDeviceBufferStreamCopyRoundtrip},
      {"CameraMask_PureCoreImageOutput", geosun::TestCameraMaskPureCoreImageOutput},
      {"Alignment_AcceptanceDecoupledSupport", geosun::TestAlignmentAcceptanceDecoupledSupport},
      {"Photometric_UntiedAndPerLensExif", geosun::TestPhotometricCalibrationUntiedAndPerLensExif},
      {"ExportNormalizedJpeg_StripsExif", geosun::TestExportNormalizedJpegStripsExif},
      {"ExportNormalizedJpeg_HighlightSafeWb", geosun::TestExportNormalizedJpegHighlightSafeWb},
      {"Monocular_LasNormalFusionAndDepthAlignment",
       geosun::TestMonocularLasNormalFusionAndDepthAlignment},
      {"RecolorPlyDiffuse_RejectsSkyCorner", geosun::TestRecolorPlyDiffuseRejectsSkyCorner},
      {"RecolorPlyDiffuse_ThinWallSingleSideHemisphere",
       geosun::TestRecolorPlyDiffuseThinWallSingleSideHemisphere},
      {"CameraCalib_InputsAndValidation", geosun::TestCameraCalibInputsAndValidation},
      {"SceneBundle_RoundtripAndBounds", geosun::TestSceneBundleRoundtripAndBounds},
      {"LasReachCache_BitExactPlyParity", geosun::TestLasReachCacheBitExactPlyParity},
      {"LasRecheck_MatchesBruteForce", geosun::TestLasRecheckMatchesBruteForce},
      {"ColmapIO_BinaryRoundtrip", geosun::TestColmapIOBinaryRoundtrip},
      {"GpuSelection_AutoAndInvalidIndex", geosun::TestGpuSelectionAutoAndInvalidIndex},
      {"ImageCodec_ColorRgbAndFastPngFilter", geosun::TestImageCodecColorRgbAndFastPngFilter},
      {"Crop_JpegMcuHeaderMatchesLibjpeg", geosun::TestCropJpegMcuHeaderMatchesLibjpeg},
      {"Crop_VignettingMapMatchesLut", geosun::TestCropVignettingMapMatchesLut},
      {"Supervision_FootprintOrMatchesAreaResize",
       geosun::TestSupervisionFootprintOrMatchesAreaResize},
      {"Supervision_IndoorOutOfBoxMapsStaticOnlyToIgnore",
       geosun::TestSupervisionIndoorOutOfBoxMapsStaticOnlyToIgnore},
      {"Supervision_OutdoorBelowHorizonNoLasValleyGuard",
       geosun::TestSupervisionOutdoorBelowHorizonNoLasValleyGuard},
      {"Supervision_LasSolidBridgesCloseWallsGuardsGlassAndFoliage",
       geosun::TestSupervisionLasSolidBridgesCloseWallsGuardsGlassAndFoliage},
      {"LasPly_ParallelAndInMemoryRecolorParity",
       geosun::TestLasPlyParallelAndInMemoryRecolorParity},
      {"SupervisionGpu_Fp32ProjectNearestParity",
       geosun::TestSupervisionGpuFp32ProjectNearestParity},
      {"SupervisionGpu_DedupVoxelCentroids", geosun::TestSupervisionGpuDedupVoxelCentroids},
      {"Cache_ReadFeatureRetrievalParityAndErrors",
       geosun::TestCacheReadFeatureRetrievalParityAndErrors},
      {"CoreImageOps_BoxFilterReferenceParityAndEdgeCases",
       geosun::TestCoreImageOpsBoxFilterReferenceParityAndEdgeCases},
      {"Model_FilterSubsetMatchesFullFilter", geosun::TestModelFilterSubsetMatchesFullFilter},
      {"Optimization_LocalVariableImagesFastPointLookup",
       geosun::TestOptimizationLocalVariableImagesFastPointLookup},
      {"SupervisionGpu_TiledMultiCameraParity",
       geosun::TestSupervisionGpuTiledMultiCameraParity},
      {"Ceres_ExplicitSchurCudaParity", geosun::TestCeresExplicitSchurCudaParity},
      {"Supervision_LasCachePlanAndFallback", geosun::TestSupervisionLasCachePlanAndFallback},
      {"Supervision_LasProjSparsePackParity", geosun::TestSupervisionLasProjSparsePackParity},
      {"Las_ExportLasPlyHashReduceParity", geosun::TestLasExportLasPlyHashReduceParity},
      {"StaticMasks_FusedDownsampleParity", geosun::TestStaticMasksFusedDownsampleParity},
      {"Frontend_RimSemanticAndTemporalFill", geosun::TestFrontendRimSemanticAndTemporalFill},
      {"KeypointDetector_BorderAndRuntimeParsing",
       geosun::TestKeypointDetectorBorderAndRuntimeParsing},
      {"Supervision_RequantizeDepthAfterMasking",
       geosun::TestSupervisionRequantizeDepthAfterMasking},
      {"RigLink_WorldOriginTranslationInvariance",
       geosun::TestRigLinkWorldOriginTranslationInvariance},
      {"Shutter_MergeSplitTracksRespectsConflictAndReprojGate",
       geosun::TestShutterMergeSplitTracksRespectsConflictAndReprojGate},
      {"StaticMasks_RigOccluderUnitSobelScale",
       geosun::TestStaticMasksRigOccluderUnitSobelScale},
      {"StaticMasks_JudgeSpanShareAndRestoreDilation",
       geosun::TestStaticMasksJudgeSpanShareAndRestoreDilation},
      {"Supervision_LasSolidPinholeMidRangeAndFullResSkyRim",
       geosun::TestSupervisionLasSolidPinholeMidRangeAndFullResSkyRim},
      {"StaticMasks_SkyBoundaryProtectsWhitePillarsAndRescuesWires",
       geosun::TestStaticMasksSkyBoundaryProtectsWhitePillarsAndRescuesWires},
      {"DynamicLasFilter_SyncMaskNearCamAndClockFallback",
       geosun::TestDynamicLasFilterSyncMaskNearCamAndClockFallback},
      {"SupervisionGpu_SurfelPlaneSnapReducesShallowBias",
       geosun::TestSupervisionGpuSurfelPlaneSnap},
      {"Monocular_ConnectedCleanLasDepthProtectsBackground",
       geosun::TestConnectedCleanLasDepthProtectsBackgroundFromSingleStray},
      {"Monocular_SparseVerifiedLasDepthAndDecoupledNormals",
       geosun::TestSparseVerifiedLasDepthAndDecoupledNormals},
      {"Monocular_SinglePassDecodeSkyInvalidSeparationAndLetterbox",
       geosun::TestMonocularSinglePassDecodeSkyInvalidSeparationAndLetterbox},
      {"Supervision_CountsAllowsDecoupledSparseDepthAndDenseNormals",
       geosun::TestCountsAllowsDecoupledSparseDepthAndDenseNormals},
      {"SupervisionGpu_SurfelStrayPointsSkipProjection",
       geosun::TestSurfelStrayPointsSkipProjection},
      {"SupervisionGpu_SubpixelSurfelNormalAndDepth",
       geosun::TestSupervisionGpuSubpixelSurfelNormalAndDepth},
      {"LasPly_CullsIsolatedStrayPoints",
       geosun::TestExportLasPlyCullsIsolatedStrayPoints},
      {"Optimization_PlaneGatePullsDriftedWallAndBoundsOutlier",
       geosun::TestOptimizationPlaneGatePullsDriftedWallAndBoundsOutlier},
      {"Alignment_ThinWallPlanesAndClutterRejection",
       geosun::TestAlignmentThinWallPlanesAndClutterRejection},
      {"LasDriftWarp_HalfSpaceSeparationAndGates",
       geosun::TestLasDriftWarpHalfSpaceSeparationAndGates},
      {"LasPly_CoverageFirstAndOrientationInvariance",
       geosun::TestExportLasPlyCoverageFirstAndOrientationInvariance},
      {"Solvers_P3PAndRobustSimilarityEdgeCases",
       geosun::TestSolversP3PAndRobustSimilarityEdgeCases},
      {"Verification_KnownRotationUsesFreePoseInliers",
       geosun::TestVerifyKnownRotationUsesFreePoseInliers},
      {"Scene_EstimateImuTimeOffsetRecoversLargeOffset",
       geosun::TestEstimateImuTimeOffsetRecoversLargeOffset},
      {"Shutter_BuildRigFramesGlitchesAndMotionStats",
       geosun::TestBuildRigFramesGlitchFilteringAndMotionStats},
      {"Sfm_GuidedRegisterStalledGrowsPointsAndCenters",
       geosun::TestGuidedRegisterStalledGrowsPointsAndCenters},
      {"LasPly_PreservesWarpedBoundsBeyondHeader",
       geosun::TestLasPlyPreservesWarpedBoundsBeyondHeader},
      {"Photometric_SmoothWbTridiagonalMatchesDense",
       geosun::TestSmoothWbChannelTridiagonalMatchesDense},
      {"Optimization_RelativeNavAndCauchyGlobalAnchor",
       geosun::TestOptimizationRelativeNavAndCauchyGlobalAnchor},
      {"Sfm_LocalNavigationTargetTracksSmoothDrift",
       geosun::TestSfmLocalNavigationTargetTracksSmoothDrift},
      {"Alignment_ThinWallCoarseVoxelAndDriftAwareCleanup",
       geosun::TestAlignmentThinWallCoarseVoxelAndDriftAwareCleanup},
      {"Verification_UnitRayFivePointAndTriangulateWideFov",
       geosun::TestVerificationUnitRayFivePointAndTriangulateWideFov},
      {"Verification_HandEyeRejectsPlanarMotionAccepts3D",
       geosun::TestVerificationHandEyeRejectsPlanarMotionAccepts3D},
      {"Shutter_NativeRollingShutterCleanupWithoutRectification",
       geosun::TestShutterNativeRollingShutterCleanupWithoutRectification},
      {"Alignment_LasPlaneIndexParityAndDistanceGate",
       geosun::TestAlignmentLasPlaneIndexParityAndDistanceGate},
      {"Shutter_PolishPlaneHysteresisAndMergeGate",
       geosun::TestShutterPolishPlaneHysteresisAndMergeGate},
      {"Optimization_GlobalNavResistsOpenChainBow",
       geosun::TestOptimizationGlobalNavResistsOpenChainBow},
      {"Alignment_BentSlamDriftUpToFiveMeters",
       geosun::TestAlignmentBentSlamDriftUpToFiveMeters},
      {"Shutter_PerImageValidationSceneFloor",
       geosun::TestShutterPerImageValidationSceneFloor},
      {"Sfm_MinMetricRangeRejectsZeroBaselineNearPoints",
       geosun::TestSfmMinMetricRangeRejectsZeroBaselineNearPoints},
      {"Shutter_ReanchorRigOutliersBentSlamAndCoherentBlock",
       geosun::TestShutterReanchorRigOutliersBentSlamAndCoherentBlock},
      {"Monocular_PhotometricBlindLasVerificationAndNormalFusion",
       geosun::TestPhotometricBlindLasVerificationAndNormalFusion},
      {"Optimization_PlaneDepthGuardAndConsecutiveSeamAudit",
       geosun::TestOptimizationPlaneDepthGuardAndConsecutiveSeamAudit},
      {"Rig_HeaderAndVerifiedPairSeamAudit",
       geosun::TestRigHeaderAndVerifiedPairSeamAudit},
      {"Optimization_SoftRigAndBodyRelativePosition",
       geosun::TestOptimizationSoftRigAndBodyRelativePosition},
      {"Shutter_ProbabilisticVelocityStationaryAndAccel",
       geosun::TestShutterProbabilisticVelocityStationaryAndAccel},
      {"Ceres_ExplicitSchurBorderedClusterPrecondSpdAndParity",
       geosun::TestExplicitSchurBorderedClusterPrecondSpdAndParity},
      {"GlobalSfm_RotationAveragingLoopOutliersImuAndRig",
       geosun::TestGlobalRotationAveragingLoopOutliersImuAndRig},
      {"GlobalSfm_PositioningAllSevenRegimes",
       geosun::TestGlobalPositioningAllSevenRegimes},
      {"GlobalSfm_EndToEndSyncAsyncAndDisconnected",
       geosun::TestGlobalSfmEndToEndSyncAndAsyncRig},
      {"GlobalSfm_PeriodicSpatialAliasingAndNegativeControls",
       geosun::TestGlobalSfmPeriodicSpatialAliasing},
      {"Core_PrepareSquareModelInput", geosun::TestCorePrepareSquareModelInput},
      {"Frontend_MasksSmallProbPostProcessAndClassIsolation",
       geosun::TestFrontendMasksSmallProbPostProcessAndClassIsolation},
      {"GpuBa_PackingAndPriorSubproblemParity",
       geosun::TestGpuBaPackingAndPriorSubproblemParity},
      {"GpuBa_NormalEquationsMatchCeres6DAnd12D",
       geosun::TestGpuBaNormalEquationsMatchCeres6DAnd12D},
      {"GpuBa_SpMvSolversAndBackSubstituteParity",
       geosun::TestGpuBaSpMvSolversAndBackSubstituteParity},
      {"GpuBa_EndToEndConvergenceBoundsAndFallback",
       geosun::TestGpuBaEndToEndConvergenceBoundsAndFallback},
  };
  for (const auto& c : cases) {
    try {
      c.fn();
      std::cout << "[PASS] " << c.name << '\n';
    } catch (const std::exception& e) {
      std::cerr << "[FAIL] " << c.name << ": " << e.what() << '\n';
      return 1;
    }
  }
  return 0;
}
