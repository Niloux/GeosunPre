#include "alignment/alignment.h"
#include "core/image.h"
#include "core/image_ops.h"
#include "core/runtime.h"
#include "gpu/device.h"
#include "geometry/camera.h"
#include "geometry/model.h"
#include "geometry/monocular.h"
#include "geometry/photometric.h"
#include "geometry/solvers.h"
#include "geometry/supervision.h"
#include "gpu/supervision_kernels.h"
#include "io/colmap.h"
#include "io/crop.h"
#include "io/las.h"
#include "io/scene.h"
#include "io/scene_bundle.h"
#include "sfm/optimization.h"
#include "sfm/shutter.h"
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
  const Json opt = Optimize(model, {cam0, cam1}, "fixed", 2, 60, {}, {}, nav, selected,
                            &solve_motion, frames, {}, false, imu_omega, {}, 0.0, custom_sigma);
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
    const Eigen::Vector3d t_lt = ql * dt + tl;
    Pose pr;
    pr.Set((gt_rig.Rotation() * q_lt).normalized(),
           gt_rig.Rotation() * t_lt + gt_rig.Translation());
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

  Camera grid;
  grid.label = "R";
  grid.width = 96;
  grid.height = 96;
  grid.params = {120.0, 120.0, 48.0, 48.0, 0.0, 0.0, 0.0, 0.0};
  const MonocularLens lens = PlanMonocularLens(grid, grid, 64, FaceHalfDegrees);
  Require(lens.faces.size() == 1, "Narrow test grid should require a single front face");

  Image allowed = Image::Create(96, 96, 1, PixelType::U8, false);
  std::memset(allowed.Data<uint8_t>(), 255, allowed.ByteSize());

  // 1) Normal fusion with ns.x == 0: previously collapsed to 0% fused or flipped 180 degrees.
  {
    FaceEstimate face;
    face.distance = Image::Create(64, 64, 1, PixelType::F32, false);
    face.normal = Image::Create(64, 64, 3, PixelType::F32, false);
    face.metric_scale = 1.0;
    face.valid = 64 * 64;
    const Eigen::Vector3f nm = Eigen::Vector3f(0.0f, 0.35f, -std::sqrt(1.0f - 0.35f * 0.35f));
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        face.distance.At<float>(y, x) = 2.0f;
        float* np = &face.normal.At<float>(y, x, 0);
        np[0] = nm.x();
        np[1] = nm.y();
        np[2] = nm.z();
      }
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    const uint32_t las_code = encode_oct({0.0f, 0.0f, -1.0f});
    std::vector<uint32_t> las_codes(96 * 96, las_code);
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x)
        las_depth.At<float>(y, x) = 2.0f;

    const MogeSsiResult res =
        EncodeMogeSsiMaps(lens, {face}, allowed, nullptr, 1, &las_depth, &las_codes);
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

  // 2) Foreground MoGe overshoot recovery + glass see-through protection.
  {
    FaceEstimate face;
    face.distance = Image::Create(64, 64, 1, PixelType::F32, false);
    face.normal = Image::Create(64, 64, 3, PixelType::F32, false);
    face.metric_scale = 1.0;
    face.valid = 64 * 64;
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        // MoGe compresses foreground/background ratio: foreground ~1.0 m and background ~3.0 m
        // both sit near ~1.0-1.5 m in raw MoGe distance.
        face.distance.At<float>(y, x) = (x < 32) ? 1.0f : 1.5f;
        float* np = &face.normal.At<float>(y, x, 0);
        np[0] = 0.0f;
        np[1] = 0.0f;
        np[2] = -1.0f;
      }
    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    const uint32_t las_code = encode_oct({0.0f, 0.0f, -1.0f});
    std::vector<uint32_t> las_codes(96 * 96, las_code);
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x) {
        // Foreground true 1.0 m (with a 12x12 glass see-through patch at 2.8 m), background 3.0 m.
        if (x >= 14 && x < 26 && y >= 42 && y < 54)
          las_depth.At<float>(y, x) = 2.8f;
        else
          las_depth.At<float>(y, x) = (x < 48) ? 1.0f : 3.0f;
      }

    const MogeSsiResult res =
        EncodeMogeSsiMaps(lens, {face}, allowed, nullptr, 1, &las_depth, &las_codes);
    const double fg_err = std::abs(double(res.metric_depth.At<float>(20, 20)) - 1.0);
    const double bg_err = std::abs(double(res.metric_depth.At<float>(20, 76)) - 3.0);
    const double glass_d = double(res.metric_depth.At<float>(48, 20));
    Require(fg_err < 0.08, "Dense foreground LAS should recover MoGe overshoot");
    Require(bg_err < 0.12, "Dense background LAS should align accurately");
    Require(glass_d < 1.35, "Glass see-through LAS patch must not pull foreground depth to background");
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
  // 4. Shallow below-horizon distant valley without LAS (or invalid MoGe) must stay Transition (192).
  Require(IsDistantNoLasBelowHorizon(pose, dir_z(-0.15), 0.f, false, 25.f, &box),
          "Distant no-LAS valley below horizon must stay in Transition band");
  Require(IsDistantNoLasBelowHorizon(pose, dir_z(-0.15), 0.f, true, 0.f, &box),
          "Invalid MoGe no-LAS valley below horizon must stay in Transition band");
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
      {"Monocular_LasNormalFusionAndDepthAlignment",
       geosun::TestMonocularLasNormalFusionAndDepthAlignment},
      {"RecolorPlyDiffuse_RejectsSkyCorner", geosun::TestRecolorPlyDiffuseRejectsSkyCorner},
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
      {"LasPly_ParallelAndInMemoryRecolorParity",
       geosun::TestLasPlyParallelAndInMemoryRecolorParity},
      {"SupervisionGpu_Fp32ProjectNearestParity",
       geosun::TestSupervisionGpuFp32ProjectNearestParity},
      {"SupervisionGpu_DedupVoxelCentroids", geosun::TestSupervisionGpuDedupVoxelCentroids},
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
