#include "core/image.h"
#include "core/image_cv.h"
#include "core/runtime.h"
#include "gpu/device.h"
#include "geometry/camera.h"
#include "geometry/model.h"
#include "io/trainer_config.h"
#include "sfm/optimization.h"
#include "sfm/shutter.h"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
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

void TestAdaptiveTrainerConfigScalingAndVramCap() {
  AdaptiveTrainerInput low_vram;
  low_vram.registered_images = 1200;
  low_vram.geom_points = 10000000;
  low_vram.vram_gb = 8.0;
  low_vram.cropbox = {-10.0, -20.0, -2.0, 30.0, 40.0, 18.0};
  low_vram.cropbox_rotation = {0.0, 0.0, 12.5};
  const auto res_8g = BuildAdaptiveTrainerConfig(low_vram);
  Require(res_8g.config.at("optimization").at("max_cap").get<uint64_t>() == 9900000ULL,
          "8 GB VRAM cap_vram mismatch");
  Require(res_8g.ply_cap == 2500000ULL, "8 GB ply_cap should saturate at 2.5M");
  Require(res_8g.config.contains("cropbox") && res_8g.config.contains("cropbox_rotation"),
          "Cropbox metadata missing");

  AdaptiveTrainerInput high_vram;
  high_vram.registered_images = 296;
  high_vram.geom_points = 800000;
  high_vram.vram_gb = 24.0;
  const auto res_24g = BuildAdaptiveTrainerConfig(high_vram);
  const auto& opt = res_24g.config.at("optimization");
  Require(opt.at("iterations").get<uint64_t>() == 20000ULL, "296-image iterations should be 20k");
  Require(opt.at("max_cap").get<uint64_t>() == 2400000ULL, "24 GB small-scene cap_geom mismatch");
  Require(res_24g.ply_cap == 1800000ULL, "Small-scene ply_cap should be 0.75 * max_cap");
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

void TestCoreImageCreateViewAndCvRoundtrip() {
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

  const cv::Mat mat = AsCvMatConst(img);
  Require(mat.rows == 4 && mat.cols == 5 && mat.channels() == 3, "AsCvMatConst shape mismatch");
  const ImageView cv_view = ViewCvMat(mat);
  Require(cv_view.data == mat.data && cv_view.width == 5 && cv_view.height == 4,
          "ViewCvMat pointer/shape mismatch");

  const cv::Mat owned = ToCvMat(img);
  const Image roundtrip = FromCvMat(owned);
  Require(roundtrip.bytes == img.bytes, "FromCvMat(ToCvMat(img)) must match bytes exactly");

  const int prev_threads = cv::getNumThreads();
  {
    OpenCvThreadsGuard guard(1);
    Require(cv::getNumThreads() == 1 || prev_threads == 0, "OpenCvThreadsGuard did not apply");
  }
  Require(cv::getNumThreads() == prev_threads, "OpenCvThreadsGuard must restore thread count");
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
      {"AdaptiveTrainerConfig_ScalingAndVramCap", geosun::TestAdaptiveTrainerConfigScalingAndVramCap},
      {"ShutterMotion_JsonRoundtrip", geosun::TestShutterMotionJsonRoundtrip},
      {"CoreImage_CreateViewAndCvRoundtrip", geosun::TestCoreImageCreateViewAndCvRoundtrip},
      {"CorePlatform_PathContainsAndSrgbToLin", geosun::TestCorePlatformPathContainsAndSrgbToLin},
      {"GpuDevice_BufferStreamCopyRoundtrip", geosun::TestGpuDeviceBufferStreamCopyRoundtrip},
      {"CameraMask_PureCoreImageOutput", geosun::TestCameraMaskPureCoreImageOutput},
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
