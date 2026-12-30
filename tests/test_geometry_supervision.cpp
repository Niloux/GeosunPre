#include "test_common.h"
#include "gpu/sky_refine_cuda.h"

namespace geosun {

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
      v.rgb_srgb_u16 = Image::Create(kGrid, kGrid, 3, PixelType::U16, false);
      v.depth_mm = Image::Create(kGrid, kGrid, 1, PixelType::U16, true);
      v.flags = Image::Create(kGrid, kGrid, 1, PixelType::U8, false);
      std::memset(v.flags.bytes.data(),
                  kPhotoFlagStatic | kPhotoFlagLowSeedGrad | kPhotoFlagLowTrackGrad,
                  v.flags.bytes.size());
      for (int y = 0; y < kGrid; ++y) {
        uint16_t* rp = v.rgb_srgb_u16.Row<uint16_t>(y);
        uint8_t* flp = v.flags.Row<uint8_t>(y);
        for (int x = 0; x < kGrid; ++x) {
          const double px_ev =
              is_outlier ? (y < kGrid / 2 ? ev + outlier_ev_bias : ev - outlier_ev_bias) : ev;
          const float val = float(0.10 * std::exp2(px_ev));
          const uint16_t u16 = LinFloatToSrgbU16(val);
          rp[3 * x + 0] = u16;
          rp[3 * x + 1] = u16;
          rp[3 * x + 2] = u16;
          if (LinToSrgb(val) >= kPhotoMaxSatSrgbThresh)
            flp[x] |= kPhotoFlagMaxSat;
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
    TempDirGuard tmp_guard("photometric_exif");
    const fs::path& tmp_dir = tmp_guard.path;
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


void TestPhotometricActiveLightInverseSquareDecoupling() {
  // Build a box-tunnel fixture where rays hit walls at x=+-1.6m or y=+-1.6m, giving real depth
  // variation (1.6 m..10 m) correlated with radial angle rho.
  auto make_tunnel_fixture = [](double true_gamma) {
    constexpr int n_frames = 24;
    constexpr double kVigC0 = -0.30;  // edge gain = 2^-0.30 ~= 0.8123
    std::vector<double> ev_l(n_frames), ev_r(n_frames), times(n_frames);
    for (int f = 0; f < n_frames; ++f) {
      ev_l[size_t(f)] = -0.5 + 1.0 * (double(f) / double(n_frames - 1));
      ev_r[size_t(f)] = ev_l[size_t(f)] + 0.15;
      times[size_t(f)] = double(f) * 0.4;
    }
    auto fx = BuildPhotometricFixture(n_frames, ev_l, ev_r, times);
    fx.model.points.clear();
    for (auto& im : fx.model.images) {
      im.pixels.clear();
      im.points.clear();
    }
    const int kGrid = fx.grids[0].width;
    const double scale = fx.grids[0].scale_x;
    const double wall_r = 2.0;
    const double ref_d = 3.0;
    // Add realistic dual-fisheye corridor walk: L faces +Z and R faces -Z (back-to-back 180 deg)
    // with lateral sway and front/back end walls so distance d is decoupled from both rho and
    // per-frame exposure (matching real handheld dual-fisheye tunnel captures).
    const Eigen::Matrix3d R_back =
        Eigen::AngleAxisd(Pi, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const double z_end_front = double(n_frames) * 1.1 + 3.0;
    const double z_end_back = -3.0;
    for (int f = 0; f < n_frames; ++f) {
      const double z_pos = double(f) * 1.1;
      const double sx = 0.65 * std::sin(double(f) * 0.65);
      const double sy = 0.45 * std::cos(double(f) * 0.50);
      for (int side = 0; side < 2; ++side) {
        const uint32_t id = uint32_t(2 * f + side);
        const Eigen::Vector3d cpos(sx, sy, z_pos + (side == 1 ? -0.1 : 0.0));
        const Eigen::Matrix3d R = (side == 0) ? Eigen::Matrix3d::Identity() : R_back;
        fx.centers[id] = cpos;
        fx.rotations[id] = R;
        fx.translations[id] = -(R * cpos);
        fx.model.images[id].pose.Set(Eigen::Quaterniond(R), -(R * cpos));
      }
    }
    auto intersect_tunnel = [&](const Eigen::Vector3d& c, const Eigen::Vector3d& ray_world,
                                double& out_d, double& out_cos) -> bool {
      double best_d = 1e9;
      Eigen::Vector3d best_n = Eigen::Vector3d::UnitX();
      auto check_plane = [&](double coord_c, double coord_r, double limit,
                             const Eigen::Vector3d& n) {
        if (std::abs(coord_r) < 1e-6)
          return;
        const double t = (limit - coord_c) / coord_r;
        if (t > 0.5 && t < 12.0 && t < best_d) {
          best_d = t;
          best_n = n;
        }
      };
      check_plane(c.x(), ray_world.x(), -wall_r, Eigen::Vector3d::UnitX());
      check_plane(c.x(), ray_world.x(), wall_r, -Eigen::Vector3d::UnitX());
      check_plane(c.y(), ray_world.y(), -wall_r, Eigen::Vector3d::UnitY());
      check_plane(c.y(), ray_world.y(), wall_r, -Eigen::Vector3d::UnitY());
      check_plane(c.z(), ray_world.z(), z_end_front, -Eigen::Vector3d::UnitZ());
      check_plane(c.z(), ray_world.z(), z_end_back, Eigen::Vector3d::UnitZ());
      if (best_d > 11.5)
        return false;
      out_d = best_d;
      out_cos = std::clamp(-ray_world.dot(best_n), 0.1, 1.0);
      return true;
    };

    for (uint32_t id = 0; id < fx.written.size(); ++id) {
      const uint32_t cid = fx.model.images[id].camera;
      const auto& g = fx.grids[cid];
      const double ev = (cid == 0) ? ev_l[id / 2] : ev_r[id / 2];
      const Eigen::Matrix3d rt = fx.rotations[id].transpose();
      auto& v = fx.views[id];
      for (int y = 0; y < kGrid; ++y) {
        uint16_t* rp = v.rgb_srgb_u16.Row<uint16_t>(y);
        uint16_t* dp = v.depth_mm.Row<uint16_t>(y);
        uint8_t* flp = v.flags.Row<uint8_t>(y);
        for (int x = 0; x < kGrid; ++x) {
          const size_t idx = size_t(y) * size_t(kGrid) + size_t(x);
          dp[x] = 0;
          flp[x] &= uint8_t(~(kPhotoFlagDepthSmooth | kPhotoFlagMaxSat));
          if (!g.domain.bytes[idx])
            continue;
          double d = 0.0, cos_inc = 1.0;
          if (!intersect_tunnel(fx.centers[id], rt * g.rays[idx], d, cos_inc))
            continue;
          dp[x] = PhotoDepthToMm(float(d));
          const double rho = double(g.rho[idx]);
          const double vig = std::exp2(kVigC0 * rho * rho);
          const double d_eff = d / std::sqrt(std::max(cos_inc, 0.4226));
          const double active_scale =
              true_gamma > 0.0 ? std::pow(d_eff / ref_d, -true_gamma) : 1.0;
          const float val =
              float(std::clamp(0.16 * std::exp2(0.5 * ev) * vig * active_scale, 0.005, 0.85));
          const uint16_t u16 = LinFloatToSrgbU16(val);
          rp[3 * x + 0] = u16;
          rp[3 * x + 1] = u16;
          rp[3 * x + 2] = u16;
          if (LinToSrgb(val) >= kPhotoMaxSatSrgbThresh)
            flp[x] |= kPhotoFlagMaxSat;
        }
      }
      // Mark smooth interior depth pixels for LAS track extraction.
      for (int y = 2; y < kGrid - 2; ++y) {
        for (int x = 2; x < kGrid - 2; ++x) {
          const float d0 = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y, x));
          if (d0 <= 0.5f)
            continue;
          const float dl = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y, x - 1)),
                      dr = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y, x + 1));
          const float du = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y - 1, x)),
                      dd = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y + 1, x));
          if (dl > 0.5f && dr > 0.5f && du > 0.5f && dd > 0.5f &&
              std::max({std::abs(dl - d0), std::abs(dr - d0), std::abs(du - d0),
                        std::abs(dd - d0)}) < 0.25f * d0) {
            v.flags.At<uint8_t>(y, x) |= kPhotoFlagDepthSmooth;
          }
        }
      }
    }

    // Add SfM points strictly on the 4 tunnel walls so SfM tracks share the exact same law.
    std::mt19937 rng(456);
    std::uniform_real_distribution<double> u_pos(-1.4, 1.4);
    for (int f = 0; f < n_frames; ++f) {
      for (int k = 0; k < 20; ++k) {
        ModelPoint pt;
        const int wall = k % 4;
        const double z = double(f) * 1.2 + 1.5 + 0.35 * double(k % 8);
        if (wall == 0)
          pt.xyz = {-wall_r, u_pos(rng), z};
        else if (wall == 1)
          pt.xyz = {wall_r, u_pos(rng), z};
        else if (wall == 2)
          pt.xyz = {u_pos(rng), -wall_r, z};
        else
          pt.xyz = {u_pos(rng), wall_r, z};
        pt.error = 0.2;
        for (uint32_t id = 0; id < fx.written.size(); ++id) {
          const Eigen::Vector3d pc = fx.rotations[id] * pt.xyz + fx.translations[id];
          if (pc.z() <= 0.6 || pc.norm() >= 10.5)
            continue;
          const auto& cam = fx.model.cameras[fx.model.images[id].camera];
          const Eigen::Vector2d px = cam.Project(pc);
          const double u = px.x() * scale - 0.5, v_c = px.y() * scale - 0.5;
          if (u < 2.0 || u >= kGrid - 3.0 || v_c < 2.0 || v_c >= kGrid - 3.0)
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
    return fx;
  };

    // 1. Active-light tunnel (gamma=1.8): detects active light, recovers gamma and true vignetting.
  {
    auto fx = make_tunnel_fixture(1.8);
    PhotometricCalibration cal = SolvePhotometricCalibration(
        fx.scene, fx.model, nullptr, fx.written, fx.rotations, fx.translations, fx.centers,
        fx.seconds, fx.grids, fx.views, 2);
    Require(cal.calibrated, "Active-light tunnel should pass photometric calibration: " +
                                cal.report.dump());
    Require(cal.active_light, "Active-light tunnel must activate inverse-square mode: " +
                                  cal.report.at("active_light").dump());
    PlanSafeHomogenization(fx.model, fx.written, fx.grids, fx.views, cal);
    Require(cal.report.at("homogenization").at("mode").get<std::string>() ==
                "active_light_passthrough",
            "Active-light homogenization must use active_light_passthrough mode");
    for (double sh : cal.pixel_ev_shift)
      RequireNearScalar(sh, 0.0, 1e-12,
                        "Active-light passthrough must leave pixel_ev_shift at zero");
    const auto& al = cal.report.at("active_light");
    Require(al.at("active").get<bool>(), "active_light report must be active");
    const double g_p50 = al.at("gamma_p50").get<double>();
    Require(g_p50 >= 1.2 && g_p50 <= 2.3, "Recovered median gamma out of expected range: " +
                                              std::to_string(g_p50));
    const double amb_h = al.at("ambient_holdout_p50_ev").get<double>();
    const double act_h = al.at("active_holdout_p50_ev").get<double>();
    Require(act_h < amb_h - 0.05 && act_h < 0.08,
            "Active-light holdout failed to drop sharply (amb=" + std::to_string(amb_h) +
                ", act=" + std::to_string(act_h) + ")");
    for (int c = 0; c < 2; ++c) {
      const double edge =
          EvaluateVignettingGain(cal.vig_coeffs_rgb[size_t(c)][1], cal.vig_order[size_t(c)], 1.0);
      RequireNearScalar(edge, std::exp2(-0.30), 0.08,
                        "Active-light vignetting corrupted by distance-angle correlation");
    }
  }

  // 2. Pure ambient tunnel (gamma=0.0): active-light mode stays OFF (zero false positives).
  {
    auto fx = make_tunnel_fixture(0.0);
    const PhotometricCalibration cal = SolvePhotometricCalibration(
        fx.scene, fx.model, nullptr, fx.written, fx.rotations, fx.translations, fx.centers,
        fx.seconds, fx.grids, fx.views, 2);
    Require(cal.calibrated, "Ambient tunnel control should pass photometric calibration");
    Require(!cal.active_light, "Ambient tunnel control must NOT trigger active-light mode");
    for (double g : cal.active_light_gamma)
      RequireNearScalar(g, 0.0, 1e-9, "Ambient tunnel gamma must stay zero");
  }

  // 3. Mixed outdoor-daylight + active-LED tunnel with asymmetric directional flashlight beam on R
  //    and daylight-to-LED illuminant color/exposure jump (models real tunnel entrances like 涵洞).
  {
    constexpr int n_frames = 24;
    constexpr int n_outdoor = 10;
    constexpr double kVigC0 = -0.30;   // shared true optical lens vignetting (edge gain 0.8123)
    constexpr double kBeamRC0 = -0.65; // strong directional flashlight cone ONLY on camera R
    std::vector<double> ev_l(n_frames), ev_r(n_frames), times(n_frames);
    for (int f = 0; f < n_frames; ++f) {
      const double base_ev = (f < n_outdoor) ? 0.60 : -0.70;
      ev_l[size_t(f)] = base_ev + 0.10 * std::sin(double(f) * 0.5);
      ev_r[size_t(f)] = ev_l[size_t(f)] + 0.15;
      times[size_t(f)] = double(f) * 0.4;
    }
    auto fx = BuildPhotometricFixture(n_frames, ev_l, ev_r, times);
    fx.model.points.clear();
    for (auto& im : fx.model.images) {
      im.pixels.clear();
      im.points.clear();
    }
    const int kGrid = fx.grids[0].width;
    const double wall_r = 2.0;
    const double ref_d = 3.0;
    const Eigen::Matrix3d R_back =
        Eigen::AngleAxisd(Pi, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const double z_end_front = double(n_frames) * 1.1 + 3.0;
    const double z_end_back = -3.0;
    for (int f = 0; f < n_frames; ++f) {
      const double z_pos = double(f) * 1.1;
      const double sx = 0.65 * std::sin(double(f) * 0.65);
      const double sy = 0.45 * std::cos(double(f) * 0.50);
      for (int side = 0; side < 2; ++side) {
        const uint32_t id = uint32_t(2 * f + side);
        const Eigen::Vector3d cpos(sx, sy, z_pos + (side == 1 ? -0.1 : 0.0));
        const Eigen::Matrix3d R = (side == 0) ? Eigen::Matrix3d::Identity() : R_back;
        fx.centers[id] = cpos;
        fx.rotations[id] = R;
        fx.translations[id] = -(R * cpos);
        fx.model.images[id].pose.Set(Eigen::Quaterniond(R), -(R * cpos));
      }
    }
    auto intersect_tunnel = [&](const Eigen::Vector3d& c, const Eigen::Vector3d& ray_world,
                                double& out_d, double& out_cos) -> bool {
      double best_d = 1e9;
      Eigen::Vector3d best_n = Eigen::Vector3d::UnitX();
      auto check_plane = [&](double coord_c, double coord_r, double limit,
                             const Eigen::Vector3d& n) {
        if (std::abs(coord_r) < 1e-6)
          return;
        const double t = (limit - coord_c) / coord_r;
        if (t > 0.5 && t < 12.0 && t < best_d) {
          best_d = t;
          best_n = n;
        }
      };
      check_plane(c.x(), ray_world.x(), -wall_r, Eigen::Vector3d::UnitX());
      check_plane(c.x(), ray_world.x(), wall_r, -Eigen::Vector3d::UnitX());
      check_plane(c.y(), ray_world.y(), -wall_r, Eigen::Vector3d::UnitY());
      check_plane(c.y(), ray_world.y(), wall_r, -Eigen::Vector3d::UnitY());
      check_plane(c.z(), ray_world.z(), z_end_front, -Eigen::Vector3d::UnitZ());
      check_plane(c.z(), ray_world.z(), z_end_back, Eigen::Vector3d::UnitZ());
      if (best_d > 11.5)
        return false;
      out_d = best_d;
      out_cos = std::clamp(-ray_world.dot(best_n), 0.1, 1.0);
      return true;
    };

    for (uint32_t id = 0; id < fx.written.size(); ++id) {
      const int f = int(id / 2);
      const uint32_t cid = fx.model.images[id].camera;
      const bool in_tunnel = (f >= n_outdoor);
      const double true_gamma = in_tunnel ? 1.6 : 0.0;
      // Warm LED shift inside tunnel: R +0.35 EV, B -0.50 EV relative to daylight G.
      const std::array<double, 3> illum_rgb =
          in_tunnel ? std::array<double, 3>{std::exp2(0.35), 1.0, std::exp2(-0.50)}
                    : std::array<double, 3>{1.0, 1.0, 1.0};
      const auto& g = fx.grids[cid];
      const double ev = (cid == 0) ? ev_l[size_t(f)] : ev_r[size_t(f)];
      const Eigen::Matrix3d rt = fx.rotations[id].transpose();
      auto& v = fx.views[id];
      for (int y = 0; y < kGrid; ++y) {
        uint16_t* rp = v.rgb_srgb_u16.Row<uint16_t>(y);
        uint16_t* dp = v.depth_mm.Row<uint16_t>(y);
        uint8_t* flp = v.flags.Row<uint8_t>(y);
        for (int x = 0; x < kGrid; ++x) {
          const size_t idx = size_t(y) * size_t(kGrid) + size_t(x);
          dp[x] = 0;
          flp[x] &= uint8_t(~(kPhotoFlagDepthSmooth | kPhotoFlagMaxSat));
          if (!g.domain.bytes[idx])
            continue;
          double d = 0.0, cos_inc = 1.0;
          if (!intersect_tunnel(fx.centers[id], rt * g.rays[idx], d, cos_inc))
            continue;
          dp[x] = PhotoDepthToMm(float(d));
          const double rho = double(g.rho[idx]);
          const double vig = std::exp2(kVigC0 * rho * rho);
          const double beam = (in_tunnel && cid == 1) ? std::exp2(kBeamRC0 * rho * rho) : 1.0;
          const double d_eff = d / std::sqrt(std::max(cos_inc, 0.4226));
          const double active_scale =
              true_gamma > 0.0 ? std::pow(d_eff / ref_d, -true_gamma) : 1.0;
          const double base = 0.18 * std::exp2(0.5 * ev) * vig * beam * active_scale;
          const float r_v = float(std::clamp(base * illum_rgb[0], 0.005, 0.85));
          const float g_v = float(std::clamp(base * illum_rgb[1], 0.005, 0.85));
          const float b_v = float(std::clamp(base * illum_rgb[2], 0.005, 0.85));
          rp[3 * x + 0] = LinFloatToSrgbU16(r_v);
          rp[3 * x + 1] = LinFloatToSrgbU16(g_v);
          rp[3 * x + 2] = LinFloatToSrgbU16(b_v);
          if (LinToSrgb(std::max({r_v, g_v, b_v})) >= kPhotoMaxSatSrgbThresh)
            flp[x] |= kPhotoFlagMaxSat;
        }
      }
      for (int y = 2; y < kGrid - 2; ++y) {
        for (int x = 2; x < kGrid - 2; ++x) {
          const float d0 = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y, x));
          if (d0 <= 0.5f)
            continue;
          const float dl = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y, x - 1)),
                      dr = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y, x + 1));
          const float du = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y - 1, x)),
                      dd = PhotoDepthMeters(v.depth_mm.At<uint16_t>(y + 1, x));
          if (dl > 0.5f && dr > 0.5f && du > 0.5f && dd > 0.5f &&
              std::max({std::abs(dl - d0), std::abs(dr - d0), std::abs(du - d0),
                        std::abs(dd - d0)}) < 0.25f * d0) {
            v.flags.At<uint8_t>(y, x) |= kPhotoFlagDepthSmooth;
          }
        }
      }
    }

    const PhotometricCalibration cal = SolvePhotometricCalibration(
        fx.scene, fx.model, nullptr, fx.written, fx.rotations, fx.translations, fx.centers,
        fx.seconds, fx.grids, fx.views, 2);
    Require(cal.calibrated && cal.active_light,
            "Mixed outdoor+tunnel active-light scene must calibrate in active_light mode: " +
                cal.report.dump());
    const auto& al = cal.report.at("active_light");
    Require(al.value("regime_decoupled", false),
            "Mixed outdoor+tunnel scene must activate illuminant regime decoupling: " + al.dump());
    // Optical vignetting is shared identically across L and R under active illumination, and
    // must NOT absorb the -0.65 EV directional flashlight beam on R.
    const double edge_l =
        EvaluateVignettingGain(cal.vig_coeffs_rgb[0][1], cal.vig_order[0], 1.0);
    const double edge_r =
        EvaluateVignettingGain(cal.vig_coeffs_rgb[1][1], cal.vig_order[1], 1.0);
    RequireNearScalar(edge_l, std::exp2(kVigC0), 0.08,
                      "Mixed scene lens L optical vignetting drifted");
    RequireNearScalar(edge_r, std::exp2(kVigC0), 0.08,
                      "Mixed scene lens R optical vignetting absorbed flashlight beam cone: " +
                          cal.report.dump());
    RequireNearScalar(edge_l, edge_r, 1e-9,
                      "Active-light shared optical vignetting must match exactly across L and R");
    // Beam edge gain on R should be strongly negative (< 0.78), while L stays near 1.0.
    const double beam_r = al.at("beam_edge_gain")[1][1].get<double>();
    Require(beam_r < 0.80,
            "Directional flashlight beam on lens R was not separated into beam_edge_gain: " +
                std::to_string(beam_r));
    // Outdoor daylight frames (f=0..7) must keep neutral WB (not pulled blue by tunnel LED).
    for (int f = 0; f < 8; ++f) {
      for (int side = 0; side < 2; ++side) {
        const uint32_t id = uint32_t(2 * f + side);
        const double rg_ratio = cal.wb_gains[id][0] / cal.wb_gains[id][1];
        const double bg_ratio = cal.wb_gains[id][2] / cal.wb_gains[id][1];
        Require(std::abs(rg_ratio - 1.0) < 0.12 && std::abs(bg_ratio - 1.0) < 0.12,
                "Outdoor daylight WB was corrupted by tunnel LED regime shift on id=" +
                    std::to_string(id) + " rg=" + std::to_string(rg_ratio) +
                    " bg=" + std::to_string(bg_ratio));
      }
    }
    // Outdoor vs tunnel macro exposure jump is decoupled, while true disk-mean L/R differences
    // (+0.075 EV outdoors; +0.075 + 0.5*kBeamRC0 = -0.250 EV inside tunnel since zero-mean beam
    // leaves true disk-mean attenuation in exposure_ev) are preserved accurately.
    double sum_amb_ev = 0.0, sum_act_ev = 0.0, sum_amb_lr = 0.0, sum_act_lr = 0.0;
    for (int f = 0; f < 8; ++f) {
      sum_amb_ev += 0.5 * (cal.exposure_ev[size_t(2 * f)] + cal.exposure_ev[size_t(2 * f + 1)]);
      sum_amb_lr += cal.exposure_ev[size_t(2 * f + 1)] - cal.exposure_ev[size_t(2 * f)];
    }
    for (int f = 14; f < 22; ++f) {
      sum_act_ev += 0.5 * (cal.exposure_ev[size_t(2 * f)] + cal.exposure_ev[size_t(2 * f + 1)]);
      sum_act_lr += cal.exposure_ev[size_t(2 * f + 1)] - cal.exposure_ev[size_t(2 * f)];
    }
    Require(std::abs(sum_amb_ev / 8.0 - sum_act_ev / 8.0) < 0.15,
            "Outdoor vs tunnel macro exposure jump was not decoupled from delivered exposure_ev");
    RequireNearScalar(sum_amb_lr / 8.0, 0.075, 0.05,
                      "Outdoor cross-lens L/R exposure consistency was distorted");
    RequireNearScalar(sum_act_lr / 8.0, 0.075 + 0.5 * kBeamRC0, 0.08,
                      "Tunnel disk-mean cross-lens L/R exposure did not reflect zero-mean beam");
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
        const uint8_t* uv = &res.normal_oct16.At<uint8_t>(y, x, 0);
        float nx = 0, ny = 0, nz = 0;
        DecodeNormalOct16(uv[0], uv[1], nx, ny, nz);
        const Eigen::Vector3d n(nx, ny, nz);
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
    const uint8_t* glass_uv = &res.normal_oct16.At<uint8_t>(48, 20, 0);
    Require(glass_uv[0] != kNormalOct16Invalid && glass_uv[1] != kNormalOct16Invalid,
            "Glass see-through pixel with zeroed depth must still retain decoupled monocular normal");
  }

  // 3) Disallowed mask-halo pixels still receive aligned metric_depth when need_geo_masks=true,
  //    while depth_u16 and normal_oct16 stay masked to invalid.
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
    const uint8_t* halo_uv = &res.normal_oct16.At<uint8_t>(48, 48, 0);
    Require(halo_uv[0] == kNormalOct16Invalid && halo_uv[1] == kNormalOct16Invalid,
            "Disallowed halo pixel must remain invalid in normal_oct16");

    const MonocularSsiResult res_no_inv =
        EncodeSupervisionMaps(lens, est, halo_allowed, &las_depth, nullptr, false);
    Require(res_no_inv.metric_depth.At<float>(48, 48) == 0.0f,
            "Disallowed pixel should be skipped when need_geo_masks=false");
  }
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

  // Regression guard for BuildIndoorSkyIgnoreGrid: a narrow indoor clerestory window opening to
  // outdoor sky (raw geo_sky 6 rows x 12 cols -> 2x8 = 16 grid pixels after 5x5 ellipse erosion,
  // exact OutOfBoxMinCompArea = 16 boundary) must NOT suffer an unintended second 3x3 erosion that
  // would erase 2-row clerestory panes to 0 pixels, while sub-16-px specks stay filtered out.
  Camera src;
  src.label = "L";
  src.width = 128;
  src.height = 128;
  src.params = {40.0, 40.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};
  src.principal_offset = {0.0, 0.0};
  const Camera sup_grid = MapCamera(src, 64);

  Eigen::Matrix3d r_cw;
  r_cw << 0.0, -1.0,  0.0,
          0.0,  0.0, -1.0,
          1.0,  0.0,  0.0;
  Pose pose;
  pose.Set(Eigen::Quaterniond(r_cw), Eigen::Vector3d::Zero());

  Image geo_sky = Image::Create(64, 64, 1, PixelType::U8, true);
  // Clerestory window in upper hemisphere (y in [8, 14), x in [22, 34)): 5x5 ellipse erosion
  // trims 2 px on each side -> y in [10, 12), x in [24, 32) = 2 * 8 = 16 grid pixels.
  for (int y = 8; y < 14; ++y)
    for (int x = 22; x < 34; ++x)
      geo_sky.At<uint8_t>(y, x) = 255;
  // Sub-threshold sky speck (5x5 -> 1 px after 5x5 erosion < 16) must be rejected.
  for (int y = 8; y < 13; ++y)
    for (int x = 44; x < 49; ++x)
      geo_sky.At<uint8_t>(y, x) = 255;

  Image raw_ignore = Image::Create(64, 64, 1, PixelType::U8, true);
  Image indoor_full = Image::Create(128, 128, 1, PixelType::U8, false);
  std::fill(indoor_full.bytes.begin(), indoor_full.bytes.end(), uint8_t(255));

  const Image sky_ignore_grid = BuildIndoorWindowSkyIgnoreGrid(
      src, sup_grid, pose, geo_sky, nullptr, indoor_full, raw_ignore);
  Require(CountNonZero(sky_ignore_grid) == 16,
          "Expected narrow 2x8 post-erosion indoor clerestory window sky pane (16 px) to be "
          "preserved intact without extra 3x3 erosion");
  Require(sky_ignore_grid.At<uint8_t>(10, 28) == 255 && sky_ignore_grid.At<uint8_t>(11, 28) == 255,
          "Clerestory window sky rows must remain marked 255 in indoor ignore grid");
  Require(sky_ignore_grid.At<uint8_t>(10, 46) == 0,
          "Sub-16-px sky speck must be rejected by connected-component filter");

  const uint64_t sky_ignored_full = ApplyIndoorOutOfBoxGridToMask(sky_ignore_grid, indoor_full);
  Require(sky_ignored_full == 64, "Expected 16 grid pixels (2x scale) to ignore 64 full-res pixels");
  for (uint8_t v : indoor_full.bytes)
    Require(v == 0 || v == 255, "Indoor window-sky masked output must stay strictly {0, 255}");
}


void TestSupervisionOutdoorOutOfBoxDemotesSolidToTransitionOnly() {
  // 128x128 outdoor fisheye source mapped onto 64x64 supervision grid; camera looks horizontally
  // (+Z_cam = +X_world, +Y_cam = -Z_world => top half rays point upward, bottom half downward).
  Camera src;
  src.label = "L";
  src.width = 128;
  src.height = 128;
  src.params = {40.0, 40.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};
  src.principal_offset = {0.0, 0.0};
  const Camera grid = MapCamera(src, 64);

  // Proper SO(3) R_cw: +X_cam = -Y_world, +Y_cam = -Z_world, +Z_cam = +X_world,
  // so det(R_cw) = +1 and up_cam = R_cw.col(2) = (0, -1, 0).
  Eigen::Matrix3d r_cw;
  r_cw << 0.0, -1.0, 0.0,
          0.0,  0.0, -1.0,
          1.0,  0.0, 0.0;
  Pose pose;
  pose.Set(Eigen::Quaterniond(r_cw), Eigen::Vector3d::Zero());

  Image geo_sky = Image::Create(64, 64, 1, PixelType::U8, true);
  for (int y = 4; y < 24; ++y)
    for (int x = 20; x < 44; ++x)
      geo_sky.At<uint8_t>(y, x) = 255;
  Image geo_invalid = Image::Create(64, 64, 1, PixelType::U8, true);
  Image geo_see_through = Image::Create(64, 64, 1, PixelType::U8, true);
  Image raw_ignore_grid = Image::Create(64, 64, 1, PixelType::U8, true);
  // Pre-existing ignore patch in top-left corner of source mask.
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 8; ++x)
      raw_ignore_grid.At<uint8_t>(y, x) = 255;

  // OOB patch covering both above-horizon distant building (grid y in [18, 28), x in [48, 60))
  // and right side of the solid lower hemisphere (grid x in [36, 56), y in [40, 60)).
  Image oob_grid = Image::Create(64, 64, 1, PixelType::U8, true);
  for (int y = 18; y < 28; ++y)
    for (int x = 48; x < 60; ++x)
      oob_grid.At<uint8_t>(y, x) = 255;
  for (int y = 40; y < 60; ++y)
    for (int x = 36; x < 56; ++x)
      oob_grid.At<uint8_t>(y, x) = 255;

  // Full-resolution static mask: mostly 255, with an explicit 0 ignore corner [0..16)x[0..16)
  // and a pre-existing 128 sky strip [0..8)x[96..128).
  Image full_mask = Image::Create(128, 128, 1, PixelType::U8, false);
  std::fill(full_mask.bytes.begin(), full_mask.bytes.end(), uint8_t(255));
  uint64_t initial_zeros = 0;
  for (int y = 0; y < 16; ++y) {
    for (int x = 0; x < 16; ++x) {
      full_mask.At<uint8_t>(y, x) = 0;
      ++initial_zeros;
    }
  }
  for (int y = 0; y < 8; ++y)
    for (int x = 96; x < 128; ++x)
      full_mask.At<uint8_t>(y, x) = 128;

  const auto summary = FuseOutdoorMaskInPlace(
      src, grid, pose, geo_sky, geo_invalid, geo_see_through,
      nullptr, nullptr, nullptr, &oob_grid, raw_ignore_grid, full_mask);

  uint64_t final_zeros = 0;
  for (uint8_t v : full_mask.bytes) {
    Require(v == 0 || v == 128 || v == kMaskExteriorTransition || v == 192 || v == 255,
            "Outdoor fused mask must stay strictly in {0, 128, 176, 192, 255}");
    if (v == 0)
      ++final_zeros;
  }
  Require(final_zeros == initial_zeros,
          "Outdoor OOB must never punch new 0 (Ignore) holes into static 255 pixels");
  Require(summary.sky_promoted > 0, "Expected upper geo_sky patch to promote 255 -> 128");
  Require(summary.oob_demoted > 0,
          "Expected outdoor OOB patches to encode into 176 (Exterior Transition Keep)");
  Require(summary.solid_keep > 0, "Expected uncovered lower-hemisphere ground to stay Solid 255");
  // Spot-check interior of lower-hemisphere OOB patch -> strictly 176.
  Require(full_mask.At<uint8_t>(96, 88) == kMaskExteriorTransition,
          "Outdoor lower-hemisphere OOB pixel must be encoded as 176 (Exterior Transition Keep)");
  // Spot-check interior of above-horizon OOB distant building (grid x=54, y=22 -> full x=108, y=44) -> strictly 176.
  Require(full_mask.At<uint8_t>(44, 108) == kMaskExteriorTransition,
          "Outdoor above-horizon OOB building pixel must be encoded as 176 (Exterior Transition Keep)");
  // Spot-check uncovered above-horizon in-box no-LAS foreground (grid x=12, y=22 -> full x=24, y=44) -> strictly 192.
  Require(full_mask.At<uint8_t>(44, 24) == 192,
          "Uncovered in-box above-horizon no-LAS pixel must remain 192 (In-Box Transition Keep)");
  // Spot-check uncovered lower-hemisphere solid ground (full-res x=32, y=96) -> strictly 255.
  Require(full_mask.At<uint8_t>(96, 32) == 255,
          "Uncovered solid ground pixel must remain 255 (Solid Keep)");
  // Spot-check promoted geo_sky center (grid x=32, y=14 -> full-res x=64, y=28) -> strictly 128.
  Require(full_mask.At<uint8_t>(28, 64) == 128,
          "Upper geo_sky center must be promoted to 128 (Sky)");

  // Sky-touching OOB silhouette check: when an out-of-box distant building directly abuts 128 Sky,
  // sky_rim_full must NOT promote the OOB building's upper edge from 176 back to 192.
  Image sky_adj_oob = Image::Create(64, 64, 1, PixelType::U8, true);
  for (int y = 4; y < 16; ++y)
    for (int x = 48; x < 62; ++x)
      sky_adj_oob.At<uint8_t>(y, x) = 255;
  Image sky_adj_mask = Image::Create(128, 128, 1, PixelType::U8, false);
  std::fill(sky_adj_mask.bytes.begin(), sky_adj_mask.bytes.end(), uint8_t(255));
  for (int y = 0; y < 8; ++y)
    for (int x = 96; x < 124; ++x)
      sky_adj_mask.At<uint8_t>(y, x) = 128;
  (void)FuseOutdoorMaskInPlace(
      src, grid, pose, Image::Create(64, 64, 1, PixelType::U8, true), geo_invalid, geo_see_through,
      nullptr, nullptr, nullptr, &sky_adj_oob, raw_ignore_grid, sky_adj_mask);
  for (int y = 8; y <= 11; ++y) {
    Require(sky_adj_mask.At<uint8_t>(y, 108) == kMaskExteriorTransition,
            "Sky-adjacent OOB building rim must stay 176 (Exterior Transition), never leak 192");
  }
  // Meanwhile, in-box foreground adjacent to 128 Sky (x=94, y=6, outside OOB) still gets 192 rim.
  Require(sky_adj_mask.At<uint8_t>(6, 95) == 192,
          "In-box foreground adjacent to 128 Sky must preserve 192 anti-aliasing rim");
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
    TempDirGuard tmp_guard("las_cache_modes");
    const fs::path& tmp = tmp_guard.path;
    std::error_code ec;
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
  TempDirGuard tmp_guard("bom_runtime");
  const fs::path& tmp = tmp_guard.path;
  std::error_code ec;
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
      Image rgb0 = Image::Create(S, S, 3, PixelType::U16, false);
      Image flags0 = Image::Create(S, S, 1, PixelType::U8, true);
      for (int y = 0; y < S; ++y) {
        uint16_t* row = rgb0.Row<uint16_t>(y);
        uint8_t* fl = flags0.Row<uint8_t>(y);
        const uint8_t* dr = domain.Row<uint8_t>(y);
        for (int x = 0; x < S; ++x) {
          float v = 0.0f;
          if (y <= 22) {
            v = 0.20f + 0.014f * float(std::max(0, y - 10));
          } else {
            v = 0.368f + 0.20f * std::sin(0.23f * float(x) + phase) *
                             std::cos(0.19f * float(y));
          }
          const uint16_t u16 = SrgbFloatToU16(v);
          row[3 * x + 0] = u16;
          row[3 * x + 1] = u16;
          row[3 * x + 2] = u16;
          if (dr[x])
            fl[x] = kPhotoFlagStatic;
        }
      }
      ctx.photo_data[id0].rgb_srgb_u16 = std::move(rgb0);
      ctx.photo_data[id0].flags = std::move(flags0);
      written.push_back(id0);

      // Camera 1: dynamic background + real fixed dark rim occluder (left rim) + isolated interior
      // dark square (far from rim, must stay unmasked).
      const uint32_t id1 = uint32_t(frames_per_cam + f);
      model.images[id1].camera = 1;
      model.images[id1].registered = true;
      ctx.centers[id1] = Eigen::Vector3d(double(f) * 1.0, 5.0, 0.0);
      Image rgb1 = Image::Create(S, S, 3, PixelType::U16, false);
      Image flags1 = Image::Create(S, S, 1, PixelType::U8, true);
      for (int y = 0; y < S; ++y) {
        uint16_t* row = rgb1.Row<uint16_t>(y);
        uint8_t* fl = flags1.Row<uint8_t>(y);
        const uint8_t* dr = domain.Row<uint8_t>(y);
        for (int x = 0; x < S; ++x) {
          float v = 0.60f + 0.25f * std::sin(0.21f * float(x) + 1.29f * float(f)) *
                                std::cos(0.17f * float(y) - 1.07f * float(f));
          if (x >= 10 && x <= 28 && y >= 74 && y <= 86)
            v = 0.05f;
          if (x >= 76 && x <= 84 && y >= 76 && y <= 84)
            v = 0.05f;
          const uint16_t u16 = SrgbFloatToU16(v);
          row[3 * x + 0] = u16;
          row[3 * x + 1] = u16;
          row[3 * x + 2] = u16;
          if (dr[x])
            fl[x] = kPhotoFlagStatic;
        }
      }
      ctx.photo_data[id1].rgb_srgb_u16 = std::move(rgb1);
      ctx.photo_data[id1].flags = std::move(flags1);
      written.push_back(id1);
    }

    DetectFixedRigOccluders(ctx, written);
    return std::tuple<std::array<Image, 2>, std::array<double, 2>, std::array<size_t, 2>, Image>{
        std::move(ctx.rig_masks), ctx.rig_mask_share, ctx.rig_selected_frames,
        std::move(ctx.photo_data[frames_per_cam].flags)};
  };

  // 1) Normal 16-frame sequence: smooth ceiling ramp on cam 0 must produce 0 mask; sharp rim
  //    occluder on cam 1 must be detected while isolated interior patch stays unmasked.
  {
    const auto [rig_masks, rig_shares, selected, cam1_flags] = run_fixture(16);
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
    Require((cam1_flags.At<uint8_t>(80, 20) & kPhotoFlagStatic) == 0 &&
                (cam1_flags.At<uint8_t>(80, 120) & kPhotoFlagStatic) != 0,
            "DetectFixedRigOccluders must clear static flag on rig pixels only");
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
    const LasSkyGuard guard = BuildLasSkyGuard(depth);
    Require(guard.At(18, 18) == LasGuardInterior,
            "Isolated 1-px pinhole must heal LasGuardInterior while keeping raw LasGuardValid == 0");
    Require((guard.At(16, 16) & (LasGuardValid | LasGuardInterior)) ==
                (LasGuardValid | LasGuardInterior),
            "Solid LAS block interior must set both LasGuardValid and LasGuardInterior");
    Require(guard.At(8, 18) == LasGuardValid && guard.At(9, 18) == LasGuardValid,
            "Outer 2 grid-px border of LAS block must set LasGuardValid only (not Interior)");
    Require(guard.At(40, 12) == LasGuardValid,
            "Isolated 1-px LAS return must set LasGuardValid only");
    int foliage_interior = 0;
    for (int y = 36; y < 56; ++y)
      for (int x = 36; x < 56; ++x)
        if (guard.At(y, x) & LasGuardInterior)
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
    LasSkyGuard guard = LasSkyGuard::Create(W, H);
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
        guard.Set(y, x, LasGuardValid);
      }
    }
    // Isolated 1-px LAS return inside flat white sky (e.g., stray hit on thin cable junction)
    // must NOT box-blur a 128->255 halo into surrounding empty white sky.
    guard.Set(215, 25, LasGuardValid);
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
    LasSkyGuard guard = LasSkyGuard::Create(W / 2, H / 2);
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
        guard.Set(y / 2, x / 2, LasGuardValid);
      }
    }
    // Stray 1-px raw LAS hit in flat white sky.
    guard.Set(175 / 2, 1500 / 2, LasGuardValid);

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
  TempDirGuard tmp_guard("dynamic_las_filter");
  const fs::path& tmp = tmp_guard.path;
  std::error_code ec;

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
  WriteImage(RigMaskCacheFile(tmp, 0), rig_mask);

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
    WriteImage(MaskCacheFile(tmp, i), m);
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
    fs::copy_file(MaskCacheFile(tmp, 3), MaskCacheFile(tmp, 4),
                  fs::copy_options::overwrite_existing);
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
  auto decode_normal_oct16 = [](const uint8_t* uv) -> Eigen::Vector3d {
    float nx = 0, ny = 0, nz = 0;
    DecodeNormalOct16(uv[0], uv[1], nx, ny, nz);
    return {nx, ny, nz};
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
    const Eigen::Vector3d n_clean = decode_normal_oct16(&res.normal_oct16.At<uint8_t>(60, 60, 0));
    Require(n_clean.y() < 0.15,
            "Verified planar pixel normal must be fused toward LAS normal (y << 0.31), got y=" +
                std::to_string(n_clean.y()));

    Require(res.verified_las_depth.At<float>(16, 16) == 0.0f &&
                res.depth_u16.At<uint16_t>(16, 16) == 0,
            "LAS hole pixel must have zero depth_u16");
    const Eigen::Vector3d n_hole = decode_normal_oct16(&res.normal_oct16.At<uint8_t>(16, 16, 0));
    RequireNearScalar(n_hole.norm(), 1.0, 0.02, "LAS hole pixel must keep unit normal");
    RequireNearScalar(n_hole.y(), double(nm_mono.y()), 0.03,
                      "LAS hole pixel must stay pure monocular normal");

    for (const auto& pt : std::array<std::pair<int, int>, 3>{{{36, 16}, {56, 16}, {76, 16}}}) {
      Require(res.verified_las_depth.At<float>(pt.second, pt.first) == 0.0f &&
                  res.depth_u16.At<uint16_t>(pt.second, pt.first) == 0,
              "Rejected penetration/ghost/normal-conflict pixel must have depth_u16 == 0");
      const Eigen::Vector3d n_rej =
          decode_normal_oct16(&res.normal_oct16.At<uint8_t>(pt.second, pt.first, 0));
      RequireNearScalar(n_rej.norm(), 1.0, 0.02, "Rejected pixel must still keep unit normal");
      RequireNearScalar(n_rej.y(), double(nm_mono.y()), 0.03,
                        "FuseLasNormals must NOT fuse rejected LAS pixels into normal_oct16");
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
    const Eigen::Vector3d n_c = decode_normal_oct16(&res.normal_oct16.At<uint8_t>(48, 48, 0));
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
    const Eigen::Vector3d n_c = decode_normal_oct16(&res.normal_oct16.At<uint8_t>(20, 20, 0));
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
    const Eigen::Vector3d n_drift = decode_normal_oct16(&res.normal_oct16.At<uint8_t>(48, 76, 0));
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
  auto decode_normal_oct16 = [](const uint8_t* uv) -> Eigen::Vector3d {
    float nx = 0, ny = 0, nz = 0;
    DecodeNormalOct16(uv[0], uv[1], nx, ny, nz);
    return {nx, ny, nz};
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
    auto write_model_manifest = [](const fs::path& dir, const Json& value) {
#ifdef GEOSUN_DELIVERY_MODE
      const std::string text = value.dump();
      const uint32_t magic = 0x314D5347u;
      const uint32_t version = 1u;
      const uint32_t json_len = static_cast<uint32_t>(text.size());
      static constexpr uint8_t kKey[16] = {
          0x47, 0x91, 0x2c, 0xd4, 0x83, 0x1e, 0xa9, 0x55,
          0x72, 0xf0, 0x3b, 0x68, 0xc6, 0x0a, 0xe2, 0x9d};
      std::vector<uint8_t> buf(12u + json_len + 8u, 0);
      std::memcpy(buf.data(), &magic, 4);
      std::memcpy(buf.data() + 4, &version, 4);
      std::memcpy(buf.data() + 8, &json_len, 4);
      for (uint32_t i = 0; i < json_len; ++i)
        buf[12u + i] = static_cast<uint8_t>(text[i]) ^ kKey[i % 16u];
      uint64_t h = 14695981039346656037ULL;
      for (size_t i = 0; i < 12u + json_len; ++i) {
        h ^= static_cast<uint64_t>(buf[i]);
        h *= 1099511628211ULL;
      }
      std::memcpy(buf.data() + 12u + json_len, &h, 8);
      std::ofstream out(dir / "index.dat", std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
      Require(static_cast<bool>(out), "Failed writing test index.dat");
#else
      WriteJson(dir / "manifest.json", value);
#endif
    };
    TempDirGuard tmp("resolve_supervision_contract");
    const fs::path legacy_dir = tmp.path / "legacy";
    const fs::path valid_dir = tmp.path / "valid";
    fs::create_directories(legacy_dir);
    fs::create_directories(valid_dir);
    write_model_manifest(
        legacy_dir,
        {{"geometry_size", 560},
         {"models",
          {{"geometry",
            {{"outputs", {"points", "normal", "mask", "metric_scale"}}}}}}});
    write_model_manifest(
        valid_dir,
        {{"geometry_size", 1008},
         {"models",
          {{"geometry",
            {{"outputs", {"normal", "logd", "sky", "see_through", "valid", "log_scale"}}}}}}});
    SupervisionOptions opts_legacy;
    bool rejected = false;
    try {
      ResolveSupervisionModels(opts_legacy, legacy_dir);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Require(rejected, "ResolveSupervisionModels must fail fast on legacy 4-output geometry manifest");
    SupervisionOptions opts_valid;
    ResolveSupervisionModels(opts_valid, valid_dir);
    Require(opts_valid.geometry_models == valid_dir,
            "ResolveSupervisionModels must accept valid 6-output geometry manifest");
#ifdef GEOSUN_DELIVERY_MODE
    // Tampered index.dat must be rejected by FNV-1a-64 checksum check.
    const fs::path bad_dir = tmp.path / "tampered";
    fs::create_directories(bad_dir);
    write_model_manifest(
        bad_dir,
        {{"geometry_size", 1008},
         {"models",
          {{"geometry",
            {{"outputs", {"normal", "logd", "sky", "see_through", "valid", "log_scale"}}}}}}});
    {
      std::fstream f(bad_dir / "index.dat", std::ios::binary | std::ios::in | std::ios::out);
      f.seekg(12);
      char c = 0;
      f.read(&c, 1);
      c ^= 0x01;
      f.seekp(12);
      f.write(&c, 1);
    }
    bool tampered_rejected = false;
    try {
      SupervisionOptions opts_bad;
      ResolveSupervisionModels(opts_bad, bad_dir);
    } catch (const std::runtime_error&) {
      tampered_rejected = true;
    }
    Require(tampered_rejected, "Tampered delivery index.dat must be rejected");
#endif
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
      const Eigen::Vector3d n = decode_normal_oct16(&res.normal_oct16.At<uint8_t>(y, 32, 0));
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
    WriteSupervisionDepthGsd(depth_dir / (name + kSupervisionDepthExt), d);
    WriteSupervisionNormalGsn(norm_dir / (name + kSupervisionNormalExt), n);
  };

  Image d0 = Image::Create(64, 64, 1, PixelType::U16, true);
  Image d1 = Image::Create(64, 64, 1, PixelType::U16, true);  // 0 depth pixels on frame 1!
  Image n_valid = Image::Create(64, 64, 2, PixelType::U8, false);
  uint8_t front_u = 0, front_v = 0;
  EncodeNormalOct16(0.0f, 0.0f, -1.0f, front_u, front_v);
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x) {
      if (y < 16)
        d0.At<uint16_t>(y, x) = 20000;  // 1024 sparse depth pixels
      uint8_t* uv = &n_valid.At<uint8_t>(y, x, 0);
      uv[0] = front_u;
      uv[1] = front_v;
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
        {"depth_format", "gsd_u16_zstd_v1"},
        {"normal_format", "gsn_oct16_zstd_v1"},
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
              {"depth_size", fs::file_size(depth_dir / (std::string("img0.jpg") + kSupervisionDepthExt))},
              {"normal_size", fs::file_size(norm_dir / (std::string("img0.jpg") + kSupervisionNormalExt))},
              {"depth_pixels", d0_cnt},
              {"normal_pixels", n0_cnt}},
             {{"image_index", 1},
              {"name", "img1.jpg"},
              {"width", 64},
              {"height", 64},
              {"depth_size", fs::file_size(depth_dir / (std::string("img1.jpg") + kSupervisionDepthExt))},
              {"normal_size", fs::file_size(norm_dir / (std::string("img1.jpg") + kSupervisionNormalExt))},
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

  // 3) Corrupted normal GSN file on zero-depth frame must still THROW.
  {
    const fs::path bad_np = norm_dir / (std::string("img1.jpg") + kSupervisionNormalExt);
    auto raw_bytes = EncodeSupervisionNormalGsn(n_valid);
    raw_bytes.back() ^= 0xFFu;
    std::ofstream out(bad_np, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(raw_bytes.data()), std::streamsize(raw_bytes.size()));
    out.close();
    bool threw_bad_norm = false;
    try {
      CheckSupervision(tmp.path, model, photos, make_summary(1024, 0, 4096, 4096));
    } catch (const std::runtime_error&) {
      threw_bad_norm = true;
    }
    Require(threw_bad_norm, "CheckSupervision must reject corrupt GSN normal file on zero-depth frame");
    write_pair("img1.jpg", d1, n_valid);
  }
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
  auto decode_normal_oct16 = [](const uint8_t* uv) -> Eigen::Vector3d {
    float nx = 0, ny = 0, nz = 0;
    DecodeNormalOct16(uv[0], uv[1], nx, ny, nz);
    return {nx, ny, nz};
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
  const Eigen::Vector3d n_tunnel = decode_normal_oct16(&res.normal_oct16.At<uint8_t>(20, 20, 0));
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
    const Eigen::Vector3d n_filled = decode_normal_oct16(&res_hole.normal_oct16.At<uint8_t>(20, 20, 0));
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

void TestA4GroundingMovableMirrorAndStaticMotionJudge() {
  // 1) BuildGroundingMaskFromProbs extracts vehicle/animal -> movable_full and mirror >= 0.70 -> mirror_full,
  //    without polluting transient_full or sky_full.
  constexpr int S = 64;
  constexpr size_t plane = size_t(S) * size_t(S);
  std::vector<float> probs(9 * plane, 0.0f);
  for (size_t i = 0; i < plane; ++i)
    probs[8 * plane + i] = 1.0f;  // valid
  auto set_box = [&](int cls, int x0, int y0, int x1, int y1, float val) {
    for (int y = y0; y < y1; ++y)
      for (int x = x0; x < x1; ++x)
        probs[size_t(cls) * plane + size_t(y) * S + size_t(x)] = val;
  };
  set_box(1, 8, 8, 20, 20, 0.85f);    // vehicle -> movable
  set_box(2, 24, 8, 32, 16, 0.65f);   // animal  -> movable
  set_box(6, 40, 8, 52, 20, 0.80f);   // mirror >= 0.70 -> mirror
  set_box(6, 40, 24, 52, 32, 0.60f);  // weak mirror < 0.70 -> ignored
  set_box(5, 8, 32, 20, 44, 0.95f);   // glass alone stays out of movable/mirror

  Image dom_full = Image::Create(S, S, 1, PixelType::U8, false);
  std::fill(dom_full.bytes.begin(), dom_full.bytes.end(), uint8_t(255));
  Image dom_aux = Image::Create(S / 4, S / 4, 1, PixelType::U8, false);
  std::fill(dom_aux.bytes.begin(), dom_aux.bytes.end(), uint8_t(255));
  Image empty_aux = Image::Create(S / 4, S / 4, 1, PixelType::U8, true);

  SquareInputTransform t{};
  t.size = S;
  t.content_w = S;
  t.content_h = S;
  GroundingMaskStats stats{};
  const auto res = BuildGroundingMaskFromProbs(probs.data(), S, t, dom_full.View(), dom_aux.View(),
                                               empty_aux.View(), empty_aux.View(), stats);
  Require(stats.movable_images == 1 && stats.mirror_images == 1,
          "Movable and mirror image counters must increment");
  Require(res.movable_full.At<uint8_t>(12, 12) == 255 &&
              res.movable_full.At<uint8_t>(12, 28) == 255,
          "Vehicle and animal >= 0.50 must populate movable_full");
  Require(res.movable_full.At<uint8_t>(38, 12) == 0 && res.mirror_full.At<uint8_t>(38, 12) == 0,
          "Glass must not enter movable_full or mirror_full");
  Require(res.mirror_full.At<uint8_t>(12, 46) == 255 && res.mirror_full.At<uint8_t>(28, 46) == 0,
          "Mirror must require >= 0.70 probability");
  Require(CountNonZero(res.person_core_full) == 0 && CountNonZero(res.sky_full) == 0,
          "Movable and mirror channels must stay isolated from person and sky");

  // 2) ClassifyMovableCandidate positive-evidence motion rules:
  using static_masks_internal::ClassifyMovableCandidate;
  Require(ClassifyMovableCandidate(4, 0, 4, 4) == "few_views",
          "Too few time-separated views (< 5) must remain static (few_views)");
  Require(ClassifyMovableCandidate(10, 2, 8, 8) == "static_movable",
          "Parked car with flagged ratio >= 0.20 must remain static");
  Require(ClassifyMovableCandidate(12, 1, 11, 2) == "static_movable",
          "Static poster/exhibit/scooter with matching RGB across views must stay static");
  Require(ClassifyMovableCandidate(10, 1, 8, 6) == "moving",
          "Moving vehicle proven by >=75% multi-point calibrated RGB disappearance must be classified moving");
  Require(ClassifyMovableCandidate(10, 1, 8, 5) == "static_movable",
          "Partial RGB mismatch (< 75% of unflagged views) must stay static to protect glossy parked cars");

  // 3) StaticMaskRules exports movable parameters and v2 judge version for cache invalidation.
  const Json rules = StaticMaskRules();
  Require(rules.contains("movable_max_range_m") && rules.contains("movable_photo_diff_l1") &&
              rules.contains("movable_min_photo_diff_share") &&
              rules.value("movable_judge_version", 0) == 2 &&
              !rules.contains("movable_max_domain_share"),
          "StaticMaskRules must export v2 movable motion-judge parameters without 15% area cap");

  // 4) SelectMovableSurfacePixels: interior core + p25 foreground band + 4x4 stratification must
  // lock onto a close moving truck wall (2.8m) instead of dense static road pixels (4.2m) at bottom
  // or guardrail leakage on the silhouette border.
  {
    Image depth_grid = Image::Create(128, 128, 1, PixelType::F32, true);
    Image comp_patch = Image::Create(64, 64, 1, PixelType::U8, false);
    std::fill(comp_patch.bytes.begin(), comp_patch.bytes.end(), uint8_t(255));
    const Rect box{20, 20, 64, 64};
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        if (y < 4 || y >= 60 || x < 4 || x >= 60) {
          // Outer border leakage onto close foreground guardrail (1.6m)
          depth_grid.At<float>(box.y + y, box.x + x) = 1.6f;
        } else if (y < 36) {
          // Upper/mid truck body wall (sparse moving LAS: every 2nd pixel has 2.8m hit)
          depth_grid.At<float>(box.y + y, box.x + x) = ((x + y) % 2 == 0) ? 2.8f : 0.0f;
        } else {
          // Bottom asphalt road / shadow under wheels (100% dense static LAS at 4.3m)
          depth_grid.At<float>(box.y + y, box.x + x) = 4.3f;
        }
      }
    }
    const auto samples = static_masks_internal::SelectMovableSurfacePixels(comp_patch, depth_grid, box);
    Require(samples.size() >= 6 && samples.size() <= static_masks_internal::MovableMaxSurfaceSamples,
            "SelectMovableSurfacePixels should stratify across multiple interior 4x4 cells");
    int on_truck = 0;
    for (const auto& s : samples) {
      Require(s.x >= 4 && s.x < 60 && s.y >= 4 && s.y < 60,
              "Interior core sampling must exclude outer border guardrail leakage");
      if (std::abs(s.depth_m - 2.8) < 0.05)
        ++on_truck;
    }
    Require(on_truck == int(samples.size()),
            "Foreground p25 band + interior core must lock onto 2.8m truck wall instead of 4.3m road");
  }

  // 5) IsMovableViewFlagged: 1 stray hit out of 12 must not flag the whole view, while >= 1/3 does.
  Require(!static_masks_internal::IsMovableViewFlagged(1, 12),
          "Single stray overlap with another passing vehicle must not flag entire view");
  Require(!static_masks_internal::IsMovableViewFlagged(3, 12),
          "Minor (<1/3) overlap must not flag entire view");
  Require(static_masks_internal::IsMovableViewFlagged(4, 12),
          "Parked vehicle overlapping >=1/3 of visible surface points must flag view");

  // 6) IsMovableDepthFreeSpace: all valid 3x3 depths strictly behind d_proj + max(0.5, 0.2*d_proj).
  {
    Image dmm = Image::Create(16, 16, 1, PixelType::U16, true);
    for (int y = 4; y <= 6; ++y)
      for (int x = 4; x <= 6; ++x)
        dmm.At<uint16_t>(y, x) = uint16_t(12000);  // 12.0 m background
    Require(static_masks_internal::IsMovableDepthFreeSpace(dmm, 5, 5, 3.0),
            "All 3x3 depths at 12m must prove free-space disappearance for d_proj=3m");
    dmm.At<uint16_t>(5, 5) = uint16_t(3100);  // 3.1 m static surface hit
    Require(!static_masks_internal::IsMovableDepthFreeSpace(dmm, 5, 5, 3.0),
            "Any matching surface depth inside 3x3 must reject free-space disappearance");
  }
}

void TestA4SeeThroughBlocksThroughGlassLasAndPreservesOpaque() {
  Camera cam;
  cam.width = 96;
  cam.height = 96;
  cam.params = {70.0, 70.0, 48.0, 48.0, 0.0, 0.0, 0.0, 0.0};
  const MonocularLens lens = PlanMonocularLens(cam, cam, 96);

  MonocularEstimate est;
  est.normal = Image::Create(96, 96, 3, PixelType::F32, false);
  est.logd = Image::Create(96, 96, 1, PixelType::F32, false);
  est.sky = Image::Create(96, 96, 1, PixelType::F32, true);
  est.see_through = Image::Create(96, 96, 1, PixelType::F32, true);
  est.valid = Image::Create(96, 96, 1, PixelType::F32, false);
  est.log_scale = std::log(2.0f);
  est.transform = {96, 0, 0, 96, 96, false};

  Image allowed = Image::Create(96, 96, 1, PixelType::U8, false);
  std::fill(allowed.bytes.begin(), allowed.bytes.end(), uint8_t(255));
  Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
  Image rgb_blind = Image::Create(96, 96, 1, PixelType::U8, true);

  // Encode front-facing normal (0, 0, -1) -> octahedral corner (hi=1, lo=1 -> x=-1,y=-1 -> z=-1).
  const uint32_t code_front = (uint32_t(1u) << 16) | 1u;
  std::vector<uint32_t> las_codes(size_t(96 * 96), code_front);

  // Left half (x < 48): opaque wall at true 2.0 m matching monocular 2.0 m.
  // Right-top (x >= 48, y < 48): backlit glass glare (see_through = 0.85, rgb_blind = 255, LAS 12 m) -> blocked.
  // Right-mid (x >= 48, 48 <= y < 72): reflective glass mismatch (see_through = 0.85, LAS 12 m vs mono 2 m) -> blocked.
  // Right-bot (x >= 48, y >= 72): clear transparent glass where LAS (2.1 m) and mono (2.0 m) strictly agree -> kept!
  size_t expected_blocked_glass_las = 0;
  for (int y = 0; y < 96; ++y) {
    for (int x = 0; x < 96; ++x) {
      float* np = &est.normal.At<float>(y, x, 0);
      np[0] = 0.f;
      np[1] = 0.f;
      np[2] = -1.f;
      est.logd.At<float>(y, x) = 0.f;
      est.valid.At<float>(y, x) = 1.f;
      const bool in_glass = (x >= 48);
      if (in_glass) {
        est.see_through.At<float>(y, x) = 0.85f;
        if (y < 72) {
          las_depth.At<float>(y, x) = 12.0f;
          if (y < 48)
            rgb_blind.At<uint8_t>(y, x) = 255;  // bright backlit window glare
          ++expected_blocked_glass_las;
        } else {
          las_depth.At<float>(y, x) = 2.1f;  // agreeing clear-glass background (log_r = 0.049 <= 0.25)
        }
      } else {
        las_depth.At<float>(y, x) = 2.0f;
      }
    }
  }

  const MonocularSsiResult res = EncodeSupervisionMaps(
      lens, est, allowed, &las_depth, &las_codes, true, rgb_blind);
  const auto& align = res.report.at("las_alignment");
  Require(align.at("las_aligned").get<bool>() && align.at("frame_depth_valid").get<bool>(),
          "Opaque half must remain aligned and valid when half the frame is see-through glass");
  RequireNearScalar(res.aligned_scale, 1.0, 0.02,
                    "Through-glass 12 m LAS returns must not bias per-frame aligned_scale");
  Require(align.at("see_through_las_excluded").get<size_t>() >
              expected_blocked_glass_las * 8 / 10,
          "See-through exclusion counter must track blocked through-glass LAS pixels");
  Require(align.at("verified_ratio").get<double>() > 0.95,
          "Excluding mismatched see-through pixels from candidate_las_pixels must preserve opaque verified_ratio");
  Require(align.at("blind_bypass_las_pixels").get<size_t>() == 0,
          "See-through glare pixels must not trigger rgb_blind LAS bypass");

  // Spot-check glass glare/mismatch (blocked) vs clear agreeing glass (kept) vs opaque wall (kept).
  Require(res.geo_see_through.At<uint8_t>(24, 72) == 255 &&
              res.geo_see_through.At<uint8_t>(60, 72) == 255 &&
              res.geo_see_through.At<uint8_t>(84, 72) == 255 &&
              res.geo_see_through.At<uint8_t>(48, 20) == 0,
          "geo_see_through mask must isolate glass region");
  Require(res.depth_u16.At<uint16_t>(24, 72) == 0 && res.depth_u16.At<uint16_t>(60, 72) == 0,
          "Through-glass mismatch and rgb_blind glare pixels must have depth_u16 == 0");
  Require(res.depth_u16.At<uint16_t>(84, 72) >= 1311 &&
              std::abs(res.verified_las_depth.At<float>(84, 72) - 2.1f) < 1e-4f,
          "Clear see-through glass where LAS and monocular strictly agree must preserve 3D parallax depth");
  Require(res.depth_u16.At<uint16_t>(48, 20) >= 1311 &&
              std::abs(res.verified_las_depth.At<float>(48, 20) - 2.0f) < 1e-4f,
          "Opaque wall pixels must preserve exact 2.0 m verified LAS depth");
}

void TestA6ExtendedCloseupScaleAndHighSupportFoliageGate() {
  const uint32_t code_front = (32768u << 16) | 32768u;
  // Normal (0, 0, -1) in octahedral encoding is corner (1, 1); (1, 0, 0) is (65535, 32768).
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
  (void)code_front;
  const uint32_t oct_front = encode_oct({0.0f, 0.0f, -1.0f});
  const uint32_t oct_ortho = encode_oct({1.0f, 0.0f, 0.0f});

  // Part 1: Close-up / scale-ambiguous tunnel where geometry-base predicts 10.0 m cavern while
  // LiDAR measures a solid 1.2 m rock wall (a = 0.12 in [0.05, 0.20)) with tight relative relief.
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
    est.log_scale = std::log(10.0f);  // raw_dist ~ 10.0 m
    est.transform = {64, 0, 0, 64, 64, false};
    Image las_depth = Image::Create(64, 64, 1, PixelType::F32, false);
    std::vector<uint32_t> las_codes(size_t(64 * 64), oct_front);
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        const float rel = 0.08f * float(x - 32) / 32.0f;
        est.logd.At<float>(y, x) = rel;
        est.valid.At<float>(y, x) = 1.0f;
        float* np = &est.normal.At<float>(y, x, 0);
        np[0] = 0.0f;
        np[1] = 0.0f;
        np[2] = -1.0f;
        las_depth.At<float>(y, x) = 1.2f * std::exp(rel);  // exact a = 0.12
      }
    }
    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes);
    const auto& al = res.report.at("las_alignment");
    Require(res.las_aligned && al.at("frame_depth_valid").get<bool>() &&
                al.at("scale_regime").get<std::string>() == "extended_closeup",
            "Tight close-up tunnel scale a=0.12 must be accepted under extended_closeup regime");
    RequireNearScalar(res.aligned_scale, 0.12, 0.01, "Close-up aligned_scale mismatch");
    Require(al.at("verified_ratio").get<double>() > 0.95 &&
                res.depth_u16.At<uint16_t>(32, 32) >= 1311,
            "Accepted close-up frame must emit verified sparse LAS depth");

    // Counterexample 1a: bimodal/noisy ratios around a=0.12 (half 0.06, half 0.24 -> log MAD ~ 0.69 > 0.22).
    Image las_noisy = Image::Create(64, 64, 1, PixelType::F32, false);
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x)
        las_noisy.At<float>(y, x) = (x < 32) ? 0.6f : 2.4f;
    const MonocularSsiResult res_noisy =
        EncodeSupervisionMaps(lens, est, allowed, &las_noisy, &las_codes);
    Require(!res_noisy.las_aligned &&
                !res_noisy.report.at("las_alignment").at("frame_depth_valid").get<bool>(),
            "Noisy/bimodal scale collapse below 0.20 must be rejected");

    // Counterexample 1b: too few samples (< 1024) at a=0.12 -> must reject.
    Image las_sparse = Image::Create(64, 64, 1, PixelType::F32, true);
    for (int y = 20; y < 44; ++y)
      for (int x = 20; x < 44; ++x)  // 576 < 1024
        las_sparse.At<float>(y, x) = 1.2f;
    const MonocularSsiResult res_sparse =
        EncodeSupervisionMaps(lens, est, allowed, &las_sparse, &las_codes);
    Require(!res_sparse.las_aligned, "Sparse < 1024 samples below 0.20 must be rejected");

    // Counterexample 1c: through-glass upper bound (a = 5.5 > 4.0) must NEVER be accepted even if tight.
    est.log_scale = std::log(2.0f);
    Image las_far = Image::Create(64, 64, 1, PixelType::F32, false);
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x)
        las_far.At<float>(y, x) = 11.0f * std::exp(est.logd.At<float>(y, x));
    const MonocularSsiResult res_far =
        EncodeSupervisionMaps(lens, est, allowed, &las_far, &las_codes);
    Require(!res_far.las_aligned, "Through-glass scale a > 4.0 must stay strictly rejected");
  }

  // Part 2: 1D consensus mode rescues skewed/bimodal foliage scale where penetrated background
  // pulls the naive median into the low-density valley between modes (keeping the strict 25%
  // frame honest gate intact!).
  {
    Camera grid;
    grid.label = "R";
    grid.width = 128;
    grid.height = 128;
    grid.params = {140.0, 140.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};
    const MonocularLens lens = PlanMonocularLens(grid, grid, 64);
    Image allowed = Image::Create(128, 128, 1, PixelType::U8, false);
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
        np[0] = 0.0f;
        np[1] = 0.0f;
        np[2] = -1.0f;
      }

    // 45% solid ground at 2.0 m (ratio = 0.50); 55% penetrated foliage in 4 flat depth layers
    // (ratios 1.5, 3.0, 6.0, 11.0 -> CleanLasDepth preserves each layer; naive median lands near
    // ~1.5 with < 25% inliers, while consensus_mode locks onto the 45% ground cluster at 0.50!).
    Image las_depth = Image::Create(128, 128, 1, PixelType::F32, false);
    std::vector<uint32_t> las_codes(size_t(128 * 128), oct_front);
    for (int y = 0; y < 128; ++y) {
      float d_row = 2.0f;
      if (y < 18) d_row = 44.0f;
      else if (y < 36) d_row = 24.0f;
      else if (y < 54) d_row = 12.0f;
      else if (y < 70) d_row = 6.0f;
      for (int x = 0; x < 128; ++x)
        las_depth.At<float>(y, x) = d_row;
    }
    const MonocularSsiResult res_mode =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, &las_codes);
    const auto& al = res_mode.report.at("las_alignment");
    Require(res_mode.las_aligned && al.at("frame_depth_valid").get<bool>() &&
                al.at("scale_regime").get<std::string>() == "consensus_mode",
            "Skewed multi-layer foliage distribution must lock onto dominant surface via consensus_mode");
    RequireNearScalar(res_mode.aligned_scale, 0.50, 0.05,
                      "Consensus mode must recover true 0.50 ground scale");
    Require(res_mode.depth_u16.At<uint16_t>(100, 64) >= 1311,
            "Dominant ground cluster must be verified after consensus_mode scale recovery");

    // Counterexample: strict 25% honest gate stays intact when dominant coherent cluster is < 25%
    // (even on a large frame with > 16k agreeing pixels if 80% have orthogonal normal conflict!).
    std::vector<uint32_t> codes_low(size_t(128 * 128), oct_ortho);
    for (int y = 104; y < 128; ++y)  // 24/128 = 18.75% < 25%
      for (int x = 0; x < 128; ++x)
        codes_low[size_t(y * 128 + x)] = oct_front;
    Image las_flat = Image::Create(128, 128, 1, PixelType::F32, false);
    for (int y = 0; y < 128; ++y)
      for (int x = 0; x < 128; ++x)
        las_flat.At<float>(y, x) = 4.0f;
    const MonocularSsiResult res_low =
        EncodeSupervisionMaps(lens, est, allowed, &las_flat, &codes_low);
    Require(!res_low.report.at("las_alignment").at("frame_depth_valid").get<bool>(),
            "Frame with < 25% verified ratio must still be rejected by honest gate");
  }
}

void TestB1SinglePassSurfelReuseAndDynamicFilterParity() {
  SelectCudaDevice(std::nullopt);
  ComputeStream stream;

  // Part 1: DedupVoxelCentroids timed aggregation preserves exact observed [min_t, max_t]
  // timestamp intervals across arbitrarily long spans (no magic duration threshold), marks
  // mixed-NaN voxels as {NaN, NaN}, and matches untimed centroids bit-for-bit.
  {
    const Vec3i origin{0, 0, 0};
    const Vec3f scale{0.001f, 0.001f, 0.001f};
    std::vector<Vec3i> pts{
        // Voxel A (0..4 mm): 3 hits in [10.0, 10.2] -> {10.0, 10.2}
        {1, 1, 1},
        {2, 2, 2},
        {3, 3, 3},
        // Voxel B (100..104 mm): 2 hits 5.0 s apart (standing person OR multi-pass static) -> {5.0, 10.0}
        {101, 101, 101},
        {103, 103, 103},
        // Voxel C (200..204 mm): 1 finite + 1 NaN -> {NaN, NaN}
        {201, 201, 201},
        {202, 202, 202},
    };
    std::vector<float> gps{10.0f, 10.1f, 10.2f, 5.0f, 10.0f, 20.0f,
                           std::numeric_limits<float>::quiet_NaN()};
    std::vector<Vec2f> out_gps;
    const auto untimed =
        supervision_gpu::DedupVoxelCentroids(pts, origin, scale, 0.005f, stream.Handle());
    const auto timed = supervision_gpu::DedupVoxelCentroids(pts, origin, scale, 0.005f,
                                                            stream.Handle(), &gps, &out_gps);
    Require(timed.size() == 3 && untimed.size() == 3 && out_gps.size() == 3,
            "DedupVoxelCentroids must emit 3 unique voxels");
    for (size_t i = 0; i < 3; ++i) {
      Require(timed[i].x == untimed[i].x && timed[i].y == untimed[i].y &&
                  timed[i].z == untimed[i].z,
              "Timed DedupVoxelCentroids centroids must match untimed centroids bit-for-bit");
    }
    bool saw_a = false, saw_b = false, saw_c = false;
    for (size_t i = 0; i < 3; ++i) {
      if (timed[i].x < 50) {
        saw_a = true;
        Require(std::isfinite(out_gps[i].x) && std::isfinite(out_gps[i].y) &&
                    std::abs(out_gps[i].x - 10.0f) < 1e-4f &&
                    std::abs(out_gps[i].y - 10.2f) < 1e-4f,
                "Single-pass voxel must preserve exact observed [min_t, max_t] interval");
      } else if (timed[i].x < 150) {
        saw_b = true;
        Require(std::isfinite(out_gps[i].x) && std::isfinite(out_gps[i].y) &&
                    std::abs(out_gps[i].x - 5.0f) < 1e-4f &&
                    std::abs(out_gps[i].y - 10.0f) < 1e-4f,
                "Long-span voxel must preserve exact [min_t, max_t] interval for endpoint filtering");
      } else {
        saw_c = true;
        Require(!std::isfinite(out_gps[i].x) && !std::isfinite(out_gps[i].y),
                "Mixed finite+NaN voxel must emit {NaN, NaN}");
      }
    }
    Require(saw_a && saw_b && saw_c, "All 3 dedup test voxels must be present");
  }

  // Part 2: SlabSurfels preserves 1-to-1 per-surfel relative GPS intervals across cell sorting.
  {
    const Vec3i origin{0, 0, 0};
    const Vec3f scale{0.001f, 0.001f, 0.001f};
    std::vector<Vec3i> pts{
        {900, 0, 0}, {300, 0, 0}, {600, 0, 0}, {0, 0, 0},  // own (4)
        {1200, 0, 0}, {1500, 0, 0},                        // halo (2)
    };
    std::vector<Vec2f> in_gps{{9.0f, 19.0f}, {3.0f, 13.0f}, {6.0f, 16.0f}, {0.0f, 10.0f}};
    std::vector<Vec2f> out_gps;
    supervision_gpu::SurfelStats st;
    const auto surfels = supervision_gpu::SlabSurfels(pts, 4, origin, scale, stream.Handle(), st,
                                                      &in_gps, &out_gps);
    Require(surfels.size() == 4 && out_gps.size() == 4, "SlabSurfels must emit 4 own surfels");
    for (size_t i = 0; i < 4; ++i) {
      const float expected = float(surfels[i].raw.x) / 100.0f;
      RequireNearScalar(out_gps[i].x, expected, 1e-5,
                        "SlabSurfels out_gps_interval.x misaligned after cell-sort compaction");
      RequireNearScalar(out_gps[i].y, expected + 10.0f, 1e-5,
                        "SlabSurfels out_gps_interval.y misaligned after cell-sort compaction");
    }
  }

  // Part 3: Full LasSurfelCache reuse (GPU-resident AND disk-streaming) + PrimeDynamicFilterClock
  // + ApplyDynamicFilter + ExportLasPly reach_point_filter parity against baseline scan-time filter.
  {
    TempDirGuard tmp("b1_surfel_reuse");
    const fs::path masks_dir = tmp.path / "masks";
    const fs::path las_path = tmp.path / "scene.las";
    fs::create_directories(masks_dir);

    Camera cam;
    cam.label = "R";
    cam.width = 256;
    cam.height = 256;
    cam.params = {120.0, 120.0, 128.0, 128.0, 0.0, 0.0, 0.0, 0.0};

    Scene scene;
    scene.las = las_path;
    scene.cameras = {cam, cam};
    Exposure exp;
    exp.id = 0;
    exp.camera = 0;
    exp.name = "00000-L.jpg";
    exp.week = 2300;
    exp.seconds = 1000.0;
    scene.images = {exp};

    Reconstruction model;
    model.cameras = {cam, cam};
    model.images.resize(1);
    model.images[0].camera = 0;
    model.images[0].registered = true;
    model.images[0].pose = Pose();  // Identity pose at origin looking along +Z

    // Mask: left half (x < 128) = static (255), right half (x >= 128) = dynamic (0).
    Image mask = Image::Create(256, 256, 1, PixelType::U8, false);
    for (int y = 0; y < 256; ++y) {
      uint8_t* row = mask.Row<uint8_t>(y);
      for (int x = 0; x < 256; ++x)
        row[x] = (x < 128) ? 255 : 0;
    }
    WriteImage(MaskCacheFile(masks_dir, 0), mask);

    const Eigen::Vector3d origin(0.0, 0.0, 0.0);
    const Eigen::Vector3d scale(0.001, 0.001, 0.001);
    std::vector<LasPoint> records;
    auto push_patch = [&](double x0, double y0, double z0, double t, uint16_t r_val) {
      // 7x7 dense patch (49 points, 1.5 cm spacing) so points pass MinNeighbours and get planar surfels.
      for (int iy = -3; iy <= 3; ++iy) {
        for (int ix = -3; ix <= 3; ++ix) {
          LasPoint p;
          p.raw = {int32_t(std::lround((x0 + ix * 0.015) / scale.x())),
                   int32_t(std::lround((y0 + iy * 0.015) / scale.y())),
                   int32_t(std::lround(z0 / scale.z()))};
          p.rgb = {r_val, r_val, r_val};
          p.classification = 0;
          p.gps_time = t;
          records.push_back(p);
        }
      }
    };
    // 1) Static left wall (x = -0.8 m, z = 2.0 m, t = 1000.0): must survive.
    push_patch(-0.80, 0.0, 2.0, 1000.0, 20000);
    // 2) Dynamic right pedestrian (x = +0.8 m, z = 2.0 m, t = 1000.1): must be culled (sync mask).
    push_patch(+0.80, 0.0, 2.0, 1000.1, 40000);
    // 3) Near-camera self-hit (x = -0.05 m, z = 0.15 m, t = 1000.0): must be culled (near cam < 0.30 m).
    push_patch(-0.05, 0.0, 0.15, 1000.0, 50000);
    // 4) Cross-pass static right surface (x = +0.8 m, z = 3.5 m, t = 1015.0): outside 0.6s window -> must survive!
    push_patch(+0.80, 0.0, 3.5, 1015.0, 30000);

    WriteSyntheticLas12Format3(las_path, origin, scale, records);
    const LasHeader header = ReadLasHeader(las_path);

    auto project_single = [&](LasSurfelCache& cache) -> Image {
      Image depth;
      ProjectLasDepths(cache, header, model, nullptr, 128,
                       [&](uint32_t, Image&& d) { depth = std::move(d); });
      return depth;
    };

    // Baseline: scan-time dynamic filtering.
    DynamicLasFilter f_base(scene, model, masks_dir, 0.0);
    const fs::path base_scratch = tmp.path / "base_scratch";
    LasSurfelCache cache_base(las_path, header, base_scratch, 256, &model, true, nullptr, &f_base,
                              nullptr, false);
    const Image depth_base = project_single(cache_base);
    const Json ply_base = ExportLasPly(las_path, header, tmp.path / "base.ply", 0.05, &model, {},
                                       {}, cache_base.ReachData().get(), 2);
    cache_base.Finish();

    const auto st_base = f_base.Stats();
    Require(st_base.synced_gps_time && st_base.clock_mode == "week_seconds",
            "Baseline dynamic filter must lock week_seconds");
    Require(st_base.culled_near_camera == 49 && st_base.culled_sync_mask == 49,
            "Baseline dynamic filter must cull 49 near-cam + 49 sync-mask points");

    auto run_reuse_case = [&](const std::string& label, int cache_mb) {
      DynamicLasFilter f_reuse(scene, model, masks_dir, 0.0);
      const fs::path reuse_scratch = tmp.path / ("reuse_" + label);
      LasSurfelCache cache_reuse(las_path, header, reuse_scratch, cache_mb, &model, true, nullptr,
                                 nullptr, nullptr, /*retain_gps_for_dynamic_filter=*/true);
      cache_reuse.PrimeDynamicFilterClock(header, f_reuse);
      Require(f_reuse.ClockChecked() && f_reuse.Stats().synced_gps_time &&
                  f_reuse.Stats().clock_mode == "week_seconds",
              "PrimeDynamicFilterClock must lock week_seconds before concurrent jobs (" + label +
                  ")");

      // PLY export runs concurrently using const FilterPointsConst callback.
      const Json ply_reuse = ExportLasPly(
          las_path, header, tmp.path / ("reuse_" + label + ".ply"), 0.05, &model, {}, {},
          cache_reuse.ReachData().get(), 2, nullptr,
          [&](const LasHeader& fh, const std::vector<LasPoint>& chunk, std::vector<uint8_t>& drop) {
            uint64_t nc = 0, sc = 0;
            f_reuse.FilterPointsConst(fh, chunk, drop, nc, sc, 2);
          });

      cache_reuse.ApplyDynamicFilter(header, f_reuse, true);
      const Image depth_reuse = project_single(cache_reuse);
      cache_reuse.Finish();

      const auto st_reuse = f_reuse.Stats();
      Require(st_reuse.clock_mode == st_base.clock_mode &&
                  st_reuse.total_tested == st_base.total_tested &&
                  st_reuse.culled_near_camera == st_base.culled_near_camera &&
                  st_reuse.culled_sync_mask == st_base.culled_sync_mask,
              "Reused surfel dynamic filter stats must match baseline (" + label + "): " +
                  st_reuse.ToJson().dump() + " vs " + st_base.ToJson().dump());

      Require(ply_reuse.at("points").get<uint64_t>() == ply_base.at("points").get<uint64_t>() &&
                  ply_reuse.at("excluded_withheld_or_noise").get<uint64_t>() ==
                      ply_base.at("excluded_withheld_or_noise").get<uint64_t>(),
              "Reused reach_cache PLY export must match baseline vertex/rejected counts (" + label +
                  ")");

      Require(depth_reuse.width == depth_base.width && depth_reuse.height == depth_base.height,
              "Projected depth dimensions mismatch");
      size_t valid_left = 0, valid_right_far = 0, leaked_dynamic = 0;
      for (int y = 0; y < depth_reuse.height; ++y) {
        for (int x = 0; x < depth_reuse.width; ++x) {
          const float dr = depth_reuse.At<float>(y, x);
          const float db = depth_base.At<float>(y, x);
          Require(std::abs(dr - db) <= 1e-4f,
                  "Reused surfel depth map differs from baseline at (" + std::to_string(x) + "," +
                      std::to_string(y) + "): " + std::to_string(dr) + " vs " + std::to_string(db));
          if (dr > 0.f) {
            if (x < depth_reuse.width / 2)
              ++valid_left;
            else if (dr > 3.0f)
              ++valid_right_far;
            else if (dr < 2.5f)
              ++leaked_dynamic;
          }
        }
      }
      Require(valid_left > 0 && valid_right_far > 0 && leaked_dynamic == 0,
              "Reused surfel projection must keep static+cross-pass and block dynamic (" + label +
                  ")");
      Require(!fs::exists(reuse_scratch),
              "Scratch directory must be cleaned up after Finish() (" + label + ")");
    };

    run_reuse_case("gpu_resident", 256);
    run_reuse_case("disk_streaming", 0);

    // Part 4: Verify FilterRawPointsFromRelIntervals handles standing pedestrians (>1.2 s span)
    // AND multi-pass static surfaces without any magic duration threshold.
    {
      // Add a second frame at t = 1003.0 s with the same right-half dynamic mask.
      Scene scene2 = scene;
      Exposure exp2 = exp;
      exp2.id = 1;
      exp2.name = "00001-L.jpg";
      exp2.seconds = 1003.0;
      scene2.images.push_back(exp2);
      Reconstruction model2 = model;
      model2.images.push_back(model.images[0]);
      WriteImage(MaskCacheFile(masks_dir, 1), mask);

      DynamicLasFilter f_int(scene2, model2, masks_dir, 0.0);
      const std::vector<Vec3i> raws{
          // 0: Standing pedestrian on right half hit at t=1000.0 and t=1003.0 (3.0 s > 1.2 s) -> DROP
          {800, 0, 2000},
          // 1: Static wall on right half occluded at t=1000.0, seen clear at t=1015.0 -> KEEP
          {800, 0, 2000},
          // 2: Static left wall hit at t=1000.0 and t=1003.0 -> KEEP
          {-800, 0, 2000},
      };
      const std::vector<Vec2f> intervals{
          {0.0f, 3.0f},
          {0.0f, 15.0f},
          {0.0f, 3.0f},
      };
      f_int.PrepareClockModeFromRelIntervals(header, 1000.0, intervals.data(), intervals.size());
      std::vector<uint8_t> drop;
      uint64_t nc = 0, sc = 0;
      f_int.FilterRawPointsFromRelIntervals(header, raws.data(), sizeof(Vec3i), 1000.0,
                                            intervals.data(), raws.size(), drop, nc, sc, 2);
      Require(drop.size() == 3 && drop[0] == 1 && drop[1] == 0 && drop[2] == 0 && nc == 0 &&
                  sc == 1,
              "Interval dynamic filter must cull 3.0s standing pedestrian and preserve multi-pass "
              "static wall");
    }
  }
}

void TestB2SkyRefineCudaParityAndPoolConcurrency() {
  // Independent CPU reference mirroring the original RefineOutdoorSkyBoundary math to prove
  // bit-exact distance transforms, LocalColorStats, GuidedFilterColor, and pore_cand parity.
  auto run_cpu_ref = [](const SkyRefineGpuParams& p, const Image& bgr, const Image& mask,
                        const Image& dom, const Image& las_lock, Image& out_alpha,
                        std::vector<uint8_t>& out_flags) -> SkyRefineGpuResult {
    using namespace static_masks_internal;
    SkyRefineGpuResult res;
    const int w = p.width, h = p.height;
    const Image sky = EqU8(mask, 128);
    const Image sky_pad = CopyMakeBorder(sky, 1, 1, 1, 1, BorderMode::Constant, 0.0);
    const Image dist_in = Crop(DistanceTransformL2(sky_pad), {1, 1, w, h});
    const Image sky_core = GtF32(dist_in, float(p.r_in));
    if (int(CountNonZero(sky_core)) < p.min_seed_count)
      return res;
    const Image active = AndU8(NeqU8(dom, 0), NeqU8(mask, 0));
    const Image editable = AndU8(active, EqU8(las_lock, 0));
    const Image dist_out = DistanceTransformL2(EqU8(sky, 0));
    const Image sky_outer = LeF32(dist_out, float(p.r_out));
    const Image sky_fg_shell = LeF32(dist_out, float(p.r_fg));
    const Image sky_canopy = LeF32(dist_out, float(p.r_canopy));
    const Image mask_255 = EqU8(mask, 255);
    Image fg_seed = OrU8(AndU8(AndNotU8(sky_fg_shell, sky_outer), mask_255),
                         AndU8(AndU8(sky_outer, mask_255), NeqU8(las_lock, 0)));
    if (int(CountNonZero(fg_seed)) < p.min_seed_count)
      fg_seed = AndU8(mask_255, NeqU8(dom, 0));
    if (int(CountNonZero(fg_seed)) < p.min_seed_count)
      return res;

    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i)
      lut[size_t(i)] = float(double(i) / 255.0);

    auto local_stats = [&](ImageView seed, int box_size, float min_var, std::array<Image, 3>& mu,
                           std::array<Image, 3>& vr) {
      const int ds_w = (w + 3) / 4, ds_h = (h + 3) / 4;
      Image dw = Image::Create(ds_w, ds_h, 1, PixelType::F64, true);
      std::array<Image, 3> dc, dc2;
      for (int c = 0; c < 3; ++c) {
        dc[c] = Image::Create(ds_w, ds_h, 1, PixelType::F64, true);
        dc2[c] = Image::Create(ds_w, ds_h, 1, PixelType::F64, true);
      }
      std::array<double, 3> gs{}, gs2{};
      size_t gc = 0;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          if (seed.Row<uint8_t>(y)[x]) {
            const uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
            const int bx = x / 4, by = y / 4;
            dw.At<double>(by, bx) += 1.0;
            ++gc;
            for (int c = 0; c < 3; ++c) {
              const double v = lut[px[c]];
              gs[c] += v;
              gs2[c] += v * v;
              dc[c].At<double>(by, bx) += v;
              dc2[c].At<double>(by, bx) += v * v;
            }
          }
      std::array<float, 3> gm{.5f, .5f, .5f}, gv{.25f, .25f, .25f};
      if (gc > 0)
        for (int c = 0; c < 3; ++c) {
          const double m = gs[c] / double(gc);
          gm[c] = float(m);
          gv[c] = std::max(min_var, float(gs2[c] / double(gc) - m * m));
        }
      const int bds = std::max(3, ((box_size + 2) / 4) | 1);
      const Image sw = BoxFilterF64(dw, bds, bds, false, BorderMode::Reflect101);
      for (int c = 0; c < 3; ++c) {
        const Image sm = BoxFilterF64(dc[c], bds, bds, false, BorderMode::Reflect101);
        const Image sm2 = BoxFilterF64(dc2[c], bds, bds, false, BorderMode::Reflect101);
        mu[c] = Image::Create(ds_w, ds_h, 1, PixelType::F32, false);
        vr[c] = Image::Create(ds_w, ds_h, 1, PixelType::F32, false);
        for (int by = 0; by < ds_h; ++by)
          for (int bx = 0; bx < ds_w; ++bx) {
            const double cnt = sw.At<double>(by, bx);
            if (cnt >= 64.0) {
              const double m = sm.At<double>(by, bx) / cnt;
              mu[c].At<float>(by, bx) = float(m);
              vr[c].At<float>(by, bx) = std::max(min_var, float(sm2.At<double>(by, bx) / cnt - m * m));
            } else if (cnt > 1.0) {
              const double m = sm.At<double>(by, bx) / cnt;
              const float v = std::max(min_var, float(sm2.At<double>(by, bx) / cnt - m * m));
              const float bl = float(cnt / 64.0);
              mu[c].At<float>(by, bx) = bl * float(m) + (1.f - bl) * gm[c];
              vr[c].At<float>(by, bx) = std::max(min_var, bl * v + (1.f - bl) * gv[c]);
            } else {
              mu[c].At<float>(by, bx) = gm[c];
              vr[c].At<float>(by, bx) = gv[c];
            }
          }
      }
    };
    std::array<Image, 3> ms, vs, mf, vf;
    local_stats(sky_core, 2 * p.r_stat + 1, 0.03f * 0.03f, ms, vs);
    local_stats(fg_seed, 2 * p.r_stat + 1, 0.05f * 0.05f, mf, vf);
    const Image p_prior = BoxFilterF32(sky, 2 * p.r_gf + 1, 2 * p.r_gf + 1, true, BorderMode::Reflect101);
    const Image band = AndU8(AndNotU8(sky_outer, sky_core), active);

    auto samp = [](const Image& g, int x, int y, int dw, int dh) {
      const float ux = std::clamp((float(x) + 0.5f) * float(g.width) / float(dw) - 0.5f, 0.f,
                                  float(std::max(0, g.width - 1)));
      const float uy = std::clamp((float(y) + 0.5f) * float(g.height) / float(dh) - 0.5f, 0.f,
                                  float(std::max(0, g.height - 1)));
      const int x0 = int(std::floor(ux)), y0 = int(std::floor(uy));
      const int x1 = std::min(x0 + 1, g.width - 1), y1 = std::min(y0 + 1, g.height - 1);
      const float fx = ux - float(x0), fy = uy - float(y0);
      const float a = g.At<float>(y0, x0) + fx * (g.At<float>(y0, x1) - g.At<float>(y0, x0));
      const float b = g.At<float>(y1, x0) + fx * (g.At<float>(y1, x1) - g.At<float>(y1, x0));
      return a + fy * (b - a);
    };

    Image p0 = Image::Create(w, h, 1, PixelType::F32, false);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        if (!mask.At<uint8_t>(y, x) || !dom.At<uint8_t>(y, x)) {
          p0.At<float>(y, x) = 0.f;
        } else if (band.At<uint8_t>(y, x)) {
          const uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
          const float c0 = lut[px[0]], c1 = lut[px[1]], c2 = lut[px[2]];
          const float d0s = c0 - samp(ms[0], x, y, w, h), d1s = c1 - samp(ms[1], x, y, w, h),
                      d2s = c2 - samp(ms[2], x, y, w, h);
          const float d0f = c0 - samp(mf[0], x, y, w, h), d1f = c1 - samp(mf[1], x, y, w, h),
                      d2f = c2 - samp(mf[2], x, y, w, h);
          const float ds2 = std::clamp(d0s * d0s / samp(vs[0], x, y, w, h) +
                                           d1s * d1s / samp(vs[1], x, y, w, h) +
                                           d2s * d2s / samp(vs[2], x, y, w, h),
                                       0.f, 36.f);
          const float df2 = std::clamp(d0f * d0f / samp(vf[0], x, y, w, h) +
                                           d1f * d1f / samp(vf[1], x, y, w, h) +
                                           d2f * d2f / samp(vf[2], x, y, w, h),
                                       0.f, 36.f);
          const float pr = std::clamp(p_prior.At<float>(y, x) / 255.f, 0.15f, 0.85f);
          const float lg = std::clamp(std::log(pr / (1.f - pr)) + 0.5f * (df2 - ds2), -20.f, 20.f);
          p0.At<float>(y, x) = 1.f / (1.f + std::exp(-lg));
        } else {
          p0.At<float>(y, x) = sky.At<uint8_t>(y, x) ? 1.f : 0.f;
        }
      }

    auto gf_coeffs = [](const std::array<Image, 3>& ch, ImageView pv, int rad,
                        std::array<Image, 3>& ma, Image& mb) {
      const int ks = 2 * rad + 1;
      auto box = [&](ImageView m) { return BoxFilterF32(m, ks, ks, true, BorderMode::Reflect101); };
      const int cw = pv.width, chh = pv.height;
      Image prod = Image::Create(cw, chh, 1, PixelType::F32, false);
      const Image mp = box(pv);
      std::array<Image, 3> mi, cip;
      for (int c = 0; c < 3; ++c) {
        mi[c] = box(ch[c]);
        for (size_t i = 0; i < prod.Pixels(); ++i)
          prod.Data<float>()[i] = ch[c].Data<float>()[i] * pv.TypedData<float>()[i];
        cip[c] = box(prod);
        for (size_t i = 0; i < prod.Pixels(); ++i)
          cip[c].Data<float>()[i] -= mi[c].Data<float>()[i] * mp.Data<float>()[i];
      }
      auto vij = [&](int i, int j, float eps) {
        for (size_t k = 0; k < prod.Pixels(); ++k)
          prod.Data<float>()[k] = ch[i].Data<float>()[k] * ch[j].Data<float>()[k];
        Image v = box(prod);
        for (size_t k = 0; k < prod.Pixels(); ++k)
          v.Data<float>()[k] = v.Data<float>()[k] - mi[i].Data<float>()[k] * mi[j].Data<float>()[k] + eps;
        return v;
      };
      const Image v00 = vij(0, 0, 1e-3f), v01 = vij(0, 1, 0.f), v02 = vij(0, 2, 0.f),
                  v11 = vij(1, 1, 1e-3f), v12 = vij(1, 2, 0.f), v22 = vij(2, 2, 1e-3f);
      std::array<Image, 3> a;
      for (int c = 0; c < 3; ++c)
        a[c] = Image::Create(cw, chh, 1, PixelType::F32, false);
      Image b = Image::Create(cw, chh, 1, PixelType::F32, false);
      for (size_t k = 0; k < prod.Pixels(); ++k) {
        const double d00 = v00.Data<float>()[k], d01 = v01.Data<float>()[k],
                     d02 = v02.Data<float>()[k], d11 = v11.Data<float>()[k],
                     d12 = v12.Data<float>()[k], d22 = v22.Data<float>()[k];
        const double adj00 = d11 * d22 - d12 * d12, adj01 = d02 * d12 - d01 * d22,
                     adj02 = d01 * d12 - d02 * d11, adj11 = d00 * d22 - d02 * d02,
                     adj12 = d02 * d01 - d00 * d12, adj22 = d00 * d11 - d01 * d01;
        const double det = d00 * adj00 + d01 * adj01 + d02 * adj02;
        const double inv = det > 1e-12 ? 1.0 / det : 0.0;
        const double k0 = cip[0].Data<float>()[k], k1 = cip[1].Data<float>()[k],
                     k2 = cip[2].Data<float>()[k];
        const double av0 = (adj00 * k0 + adj01 * k1 + adj02 * k2) * inv;
        const double av1 = (adj01 * k0 + adj11 * k1 + adj12 * k2) * inv;
        const double av2 = (adj02 * k0 + adj12 * k1 + adj22 * k2) * inv;
        a[0].Data<float>()[k] = float(av0);
        a[1].Data<float>()[k] = float(av1);
        a[2].Data<float>()[k] = float(av2);
        b.Data<float>()[k] = float(double(mp.Data<float>()[k]) - av0 * mi[0].Data<float>()[k] -
                                   av1 * mi[1].Data<float>()[k] - av2 * mi[2].Data<float>()[k]);
      }
      ma = {box(a[0]), box(a[1]), box(a[2])};
      mb = box(b);
    };

    out_alpha = Image::Create(w, h, 1, PixelType::F32, false);
    const bool use_sub = p.allow_half_sub_gf && p.r_gf >= 6 && w >= 64 && h >= 64;
    std::array<Image, 3> ma;
    Image mb;
    if (use_sub) {
      const int sw = w / 2, sh = h / 2;
      const Image p_sub = Resize(p0, sw, sh, ResizeMode::Area);
      std::array<Image, 3> ch_full, ch_sub;
      for (int c = 0; c < 3; ++c)
        ch_full[c] = Image::Create(w, h, 1, PixelType::F32, false);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          for (int c = 0; c < 3; ++c)
            ch_full[c].At<float>(y, x) = lut[bgr.Row<uint8_t>(y)[3 * x + c]];
      for (int c = 0; c < 3; ++c)
        ch_sub[c] = Resize(ch_full[c], sw, sh, ResizeMode::Area);
      gf_coeffs(ch_sub, p_sub, std::max(2, (p.r_gf + 1) / 2), ma, mb);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          if (!band.At<uint8_t>(y, x)) {
            out_alpha.At<float>(y, x) = p0.At<float>(y, x);
          } else {
            const uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
            out_alpha.At<float>(y, x) = std::clamp(
                samp(ma[0], x, y, w, h) * lut[px[0]] + samp(ma[1], x, y, w, h) * lut[px[1]] +
                    samp(ma[2], x, y, w, h) * lut[px[2]] + samp(mb, x, y, w, h),
                0.f, 1.f);
          }
        }
    } else {
      std::array<Image, 3> ch;
      for (int c = 0; c < 3; ++c)
        ch[c] = Image::Create(w, h, 1, PixelType::F32, false);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          for (int c = 0; c < 3; ++c)
            ch[c].At<float>(y, x) = lut[bgr.Row<uint8_t>(y)[3 * x + c]];
      gf_coeffs(ch, p0, p.r_gf, ma, mb);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          if (!band.At<uint8_t>(y, x)) {
            out_alpha.At<float>(y, x) = p0.At<float>(y, x);
          } else {
            const uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
            out_alpha.At<float>(y, x) = std::clamp(
                ma[0].At<float>(y, x) * lut[px[0]] + ma[1].At<float>(y, x) * lut[px[1]] +
                    ma[2].At<float>(y, x) * lut[px[2]] + mb.At<float>(y, x),
                0.f, 1.f);
          }
        }
    }

    out_flags.assign(size_t(w) * size_t(h), 0);
    uint64_t pc = 0;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const size_t idx = size_t(y) * size_t(w) + size_t(x);
        const bool is_b = band.At<uint8_t>(y, x) != 0;
        const bool rescued = is_b && mask.At<uint8_t>(y, x) == 128 &&
                             out_alpha.At<float>(y, x) < p.alpha_threshold;
        const bool is_255 = (mask.At<uint8_t>(y, x) == 255) || rescued;
        uint8_t f = 0;
        if (is_b)
          f |= kSkyRefineFlagBand;
        if (is_255)
          f |= kSkyRefineFlagMaskIs255;
        if (editable.At<uint8_t>(y, x))
          f |= kSkyRefineFlagEditable;
        if (sky_canopy.At<uint8_t>(y, x) && !sky.At<uint8_t>(y, x) &&
            editable.At<uint8_t>(y, x) && mask.At<uint8_t>(y, x) == 255) {
          const uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
          const float b = lut[px[0]], g = lut[px[1]], r = lut[px[2]];
          const float lum = 0.114f * b + 0.587f * g + 0.299f * r;
          if (std::max({b, g, r}) - std::min({b, g, r}) <= 0.12f) {
            const float ms0 = samp(ms[0], x, y, w, h), ms1 = samp(ms[1], x, y, w, h),
                        ms2 = samp(ms[2], x, y, w, h);
            const float vs0 = samp(vs[0], x, y, w, h), vs1 = samp(vs[1], x, y, w, h),
                        vs2 = samp(vs[2], x, y, w, h);
            const float mu_l = 0.114f * ms0 + 0.587f * ms1 + 0.299f * ms2;
            const float var_l =
                0.114f * 0.114f * vs0 + 0.587f * 0.587f * vs1 + 0.299f * 0.299f * vs2;
            if (lum >= std::max(0.70f, mu_l - 1.5f * std::sqrt(var_l))) {
              const float d0 = b - ms0, d1 = g - ms1, d2 = r - ms2;
              if (d0 * d0 / vs0 + d1 * d1 / vs1 + d2 * d2 / vs2 <= 4.f) {
                f |= kSkyRefineFlagPoreCand;
                ++pc;
              }
            }
          }
        }
        out_flags[idx] = f;
      }
    }
    res.valid = true;
    res.pore_count = pc;
    return res;
  };

  auto make_scene = [](int w, int h, bool fallback_fg) {
    Image bgr = Image::Create(w, h, 3, PixelType::U8, false);
    Image mask = Image::Create(w, h, 1, PixelType::U8, false);
    Image dom = Image::Create(w, h, 1, PixelType::U8, false);
    Image las = Image::Create(w, h, 1, PixelType::U8, true);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const bool in_dom = !(x < 6 && y < 6);
        dom.At<uint8_t>(y, x) = in_dom ? 255 : 0;
        const int horizon = (h * 55) / 100 + int(10.0 * std::sin(double(x) * 0.05));
        uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
        if (y < horizon) {
          px[0] = uint8_t(235 + (x % 15));
          px[1] = uint8_t(230 + (y % 15));
          px[2] = uint8_t(225 + ((x + y) % 15));
          mask.At<uint8_t>(y, x) = 128;
        } else {
          px[0] = uint8_t(35 + (x % 20));
          px[1] = uint8_t(65 + (y % 25));
          px[2] = uint8_t(30 + ((x + y) % 20));
          mask.At<uint8_t>(y, x) = (fallback_fg && y < horizon + 35) ? 0 : 255;
        }
      }
    }
    // Dark wire inside sky band.
    for (int y = (h * 52) / 100; y < (h * 52) / 100 + 3; ++y)
      for (int x = 30; x < w - 30; ++x) {
        uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
        px[0] = 15;
        px[1] = 18;
        px[2] = 20;
      }
    // Bright canopy pore inside foliage (un-guarded) and a second LAS-guarded pore.
    for (int y = (h * 66) / 100; y < (h * 66) / 100 + 5; ++y) {
      for (int x = 50; x < 55; ++x) {
        uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
        px[0] = 242;
        px[1] = 241;
        px[2] = 240;
      }
      for (int x = 110; x < 115; ++x) {
        uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
        px[0] = 242;
        px[1] = 241;
        px[2] = 240;
        las.At<uint8_t>(y, x) = 255;
      }
    }
    return std::tuple<Image, Image, Image, Image>{std::move(bgr), std::move(mask), std::move(dom),
                                                  std::move(las)};
  };

  SkyRefineGpuWorkspace ws;
  struct CaseCfg {
    int w, h;
    bool sub, fallback_fg;
    const char* label;
  };
  const std::vector<CaseCfg> cfgs{
      {197, 139, false, false, "odd_direct"},
      {197, 139, true, false, "odd_half_sub"},
      {196, 140, true, false, "even_half_sub"},
      {180, 140, false, true, "fallback_fg_seed"},
  };

  for (const auto& cfg : cfgs) {
    auto [bgr, mask, dom, las] = make_scene(cfg.w, cfg.h, cfg.fallback_fg);
    SkyRefineGpuParams p;
    p.width = cfg.w;
    p.height = cfg.h;
    p.r_in = 6;
    p.r_out = 12;
    p.r_fg = 20;
    p.r_gf = 6;
    p.r_canopy = 40;
    p.r_stat = 32;
    p.min_seed_count = 16;
    p.allow_half_sub_gf = cfg.sub;
    p.alpha_threshold = 0.35f;

    Image cpu_alpha;
    std::vector<uint8_t> cpu_flags;
    const SkyRefineGpuResult cpu_res = run_cpu_ref(p, bgr, mask, dom, las, cpu_alpha, cpu_flags);
    Require(cpu_res.valid, std::string("CPU ref must be valid for ") + cfg.label);

    Image gpu_alpha = Image::Create(cfg.w, cfg.h, 1, PixelType::F32, false);
    std::vector<uint8_t> gpu_flags(size_t(cfg.w) * size_t(cfg.h), 0);
    const SkyRefineGpuResult gpu_res =
        ws.Run(p, bgr.Data<uint8_t>(), mask.Data<uint8_t>(), dom.Data<uint8_t>(),
               las.Data<uint8_t>(), gpu_alpha.Data<float>(), gpu_flags.data());
    Require(gpu_res.valid, std::string("GPU run must be valid for ") + cfg.label);

    const size_t n = size_t(cfg.w) * size_t(cfg.h);
    double max_abs = 0.0, sum_abs = 0.0;
    size_t exact_band_edit_mismatch = 0, flag_mismatch = 0;
    for (size_t i = 0; i < n; ++i) {
      const double d = std::abs(double(gpu_alpha.Data<float>()[i]) - double(cpu_alpha.Data<float>()[i]));
      max_abs = std::max(max_abs, d);
      sum_abs += d;
      const uint8_t be_mask = kSkyRefineFlagBand | kSkyRefineFlagEditable;
      if ((gpu_flags[i] & be_mask) != (cpu_flags[i] & be_mask))
        ++exact_band_edit_mismatch;
      if (gpu_flags[i] != cpu_flags[i])
        ++flag_mismatch;
    }
    const double mean_abs = sum_abs / double(n);
    Require(exact_band_edit_mismatch == 0,
            std::string("Band/editable flags must be bit-exact for ") + cfg.label);
    Require(max_abs < 5e-4 && mean_abs < 5e-5,
            std::string("GPU alpha_sky drifted from CPU reference for ") + cfg.label +
                " (max=" + std::to_string(max_abs) + ", mean=" + std::to_string(mean_abs) + ")");
    Require(flag_mismatch * 2000 <= n,
            std::string("GPU output flag mismatch exceeded 0.05% for ") + cfg.label);
  }

  // Early-exit check when sky_core < min_seed_count.
  {
    auto [bgr, mask, dom, las] = make_scene(96, 96, false);
    std::fill(mask.bytes.begin(), mask.bytes.end(), uint8_t(255));
    mask.At<uint8_t>(10, 10) = 128;
    SkyRefineGpuParams p;
    p.width = 96;
    p.height = 96;
    p.r_in = 6;
    p.r_out = 10;
    p.r_fg = 16;
    p.r_gf = 4;
    p.r_canopy = 24;
    p.r_stat = 16;
    p.min_seed_count = 16;
    Image alpha = Image::Create(96, 96, 1, PixelType::F32, false);
    std::vector<uint8_t> flags(96 * 96, 0);
    const SkyRefineGpuResult r = ws.Run(p, bgr.Data<uint8_t>(), mask.Data<uint8_t>(),
                                        dom.Data<uint8_t>(), las.Data<uint8_t>(),
                                        alpha.Data<float>(), flags.data());
    Require(!r.valid, "Tiny sky_core must early-exit with valid=false");
  }

  // Multi-threaded SkyRefineGpuPool(2) determinism across 8 concurrent threads & varying sizes.
  {
    SkyRefineGpuPool pool(2);
    auto [bgr0, mask0, dom0, las0] = make_scene(211, 149, false);
    SkyRefineGpuParams p0;
    p0.width = 211;
    p0.height = 149;
    p0.r_in = 6;
    p0.r_out = 12;
    p0.r_fg = 20;
    p0.r_gf = 6;
    p0.r_canopy = 40;
    p0.r_stat = 32;
    p0.min_seed_count = 16;
    p0.allow_half_sub_gf = false;
    p0.alpha_threshold = 0.35f;

    Image ref_alpha = Image::Create(p0.width, p0.height, 1, PixelType::F32, false);
    std::vector<uint8_t> ref_flags(size_t(p0.width) * size_t(p0.height), 0);
    const SkyRefineGpuResult ref_res =
        ws.Run(p0, bgr0.Data<uint8_t>(), mask0.Data<uint8_t>(), dom0.Data<uint8_t>(),
               las0.Data<uint8_t>(), ref_alpha.Data<float>(), ref_flags.data());
    Require(ref_res.valid, "Reference workspace run must succeed");

    std::atomic<int> failures{0};
    ParallelFor(8, 8, 1, [&](size_t) {
      Image a = Image::Create(p0.width, p0.height, 1, PixelType::F32, false);
      std::vector<uint8_t> f(size_t(p0.width) * size_t(p0.height), 0);
      const SkyRefineGpuResult r =
          pool.Run(p0, bgr0.Data<uint8_t>(), mask0.Data<uint8_t>(), dom0.Data<uint8_t>(),
                   las0.Data<uint8_t>(), a.Data<float>(), f.data());
      if (!r.valid || r.pore_count != ref_res.pore_count || f != ref_flags ||
          a.bytes != ref_alpha.bytes)
        failures.fetch_add(1);
    });
    Require(failures.load() == 0, "SkyRefineGpuPool must be bit-exact across concurrent workers");
  }
}

void TestStaticMasksCompactBuffersAndLifecycle() {
  using namespace static_masks_internal;
  // 1) BitMask2D: 8x smaller than U8, bit-exact on non-multiple-of-8 dimensions, validates input.
  {
    constexpr int W = 13, H = 11;
    Image u8 = Image::Create(W, H, 1, PixelType::U8, true);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        u8.At<uint8_t>(y, x) = ((x * 5 + y * 3) % 7 == 0) ? uint8_t(80) : uint8_t(79);
    BitMask2D bm = BitMask2D::PackGeU8(u8, 80);
    Require(bm.bits.size() == (size_t(W * H) + 7u) / 8u, "BitMask2D must pack 8 pixels per byte");
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        Require(bm.Get(y, x) == (u8.At<uint8_t>(y, x) >= 80),
                "BitMask2D::PackGeU8 bit mismatch");
    Image moved_from = std::move(u8);
    (void)moved_from;
    Require(BitMask2D::PackGeU8(u8.View(), 80).Empty(),
            "BitMask2D::PackGeU8 on moved-from/empty image must return empty");
    bool bad_type_threw = false;
    try {
      Image f32 = Image::Create(4, 4, 1, PixelType::F32, true);
      (void)BitMask2D::PackGeU8(f32, 80);
    } catch (const std::runtime_error&) {
      bad_type_threw = true;
    }
    Require(bad_type_threw, "BitMask2D::PackGeU8 must reject non-U8/multi-channel images");
  }

  // 2) LasSkyGuard: 4x smaller than U8, isolated 2-bit slots on non-multiple-of-4 dimensions.
  {
    constexpr int W = 13, H = 11;
    LasSkyGuard g = LasSkyGuard::Create(W, H);
    Require(g.packed.size() == (size_t(W * H) + 3u) / 4u,
            "LasSkyGuard must pack 4 pixels per byte");
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        g.Set(y, x, uint8_t((y * W + x) & 3));
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        Require(g.At(y, x) == uint8_t((y * W + x) & 3),
                "LasSkyGuard::Set/At bit-slot mismatch");
    // Verify Set clears previously set high bit (pixel (5, 6) was 3) before Or sets it back.
    Require(g.At(5, 6) == 3, "Precondition: pixel (5, 6) must start with both bits set");
    g.Set(5, 6, LasGuardValid);
    Require(g.At(5, 6) == LasGuardValid,
            "LasSkyGuard::Set must clear previously set bits in the slot");
    g.Set(5, 6, 0);
    Require(g.At(5, 6) == 0, "LasSkyGuard::Set(0) must clear all bits in the slot");
    g.Set(5, 6, 0xFF);
    Require(g.At(5, 6) == 0x03 && g.At(5, 5) == uint8_t((5 * W + 5) & 3) &&
                g.At(5, 7) == uint8_t((5 * W + 7) & 3),
            "LasSkyGuard::Set must mask high bits without corrupting neighbor slots");
    g.Set(5, 6, LasGuardValid);
    g.Or(5, 6, LasGuardInterior);
    Require(g.At(5, 6) == (LasGuardValid | LasGuardInterior),
            "LasSkyGuard::Or must combine flags without disturbing neighbors");
    Require(g.At(5, 5) == uint8_t((5 * W + 5) & 3) && g.At(5, 7) == uint8_t((5 * W + 7) & 3),
            "LasSkyGuard::Or must not corrupt adjacent pixels in same byte");
  }

  // 3) Compact sRGB U16 + millimeter depth roundtrip & non-finite / saturation edge cases.
  {
    const auto& lut = SrgbU16ToLinLut();
    for (float lin : {0.005f, 0.0137f, 0.18f, 0.539f, 0.99f}) {
      const uint16_t u16 = LinFloatToSrgbU16(lin);
      const float back = lut[u16];
      RequireNearScalar(back, lin, 1.5e-4, "LinFloatToSrgbU16 -> SrgbU16ToLinLut roundtrip drift");
    }
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    Require(LinToSrgb(nan_f) == 0.0f && LinToSrgb(-0.5f) == 0.0f && LinToSrgb(2.0f) == 1.0f,
            "LinToSrgb must clamp NaN/negative to 0 and >1 to 1");
    Require(SrgbFloatToU16(nan_f) == 0 && SrgbFloatToU16(-1.0f) == 0 &&
                SrgbFloatToU16(1.5f) == 65535 && SrgbFloatToU16(inf_f) == 65535,
            "SrgbFloatToU16 must saturate NaN/negative to 0 and >=1/+inf to 65535");
    const uint16_t rgb_non_gray[3] = {SrgbFloatToU16(0.80f), SrgbFloatToU16(0.40f),
                                      SrgbFloatToU16(0.10f)};
    const double expected_lum = 0.299 * 0.80 + 0.587 * 0.40 + 0.114 * 0.10;
    RequireNearScalar(SrgbU16Luminance(rgb_non_gray), expected_lum, 1e-4,
                      "SrgbU16Luminance non-gray RGB channel-weight mismatch");
    Require(PhotoDepthToMm(0.0f) == 0 && PhotoDepthToMm(-1.0f) == 0 &&
                PhotoDepthToMm(nan_f) == 0 && PhotoDepthToMm(inf_f) == 0,
            "Non-positive and non-finite depths must encode to 0 mm");
    Require(PhotoDepthToMm(65.535f) == 65535 && PhotoDepthToMm(100.0f) == 65535 &&
                PhotoDepthToMm(1e9f) == 65535,
            "Large finite depths (>= 65.535 m, including 1e9 m) must saturate to 65535 mm");
    RequireNearScalar(PhotoDepthMeters(PhotoDepthToMm(12.345f)), 12.345, 0.001,
                      "PhotoDepthToMm roundtrip mismatch");
  }

  // 4) DetectPhotometricTransients: calibrated in-place diffuse_bgr -> srgb_cal + early frees,
  //    indoor !keep_sky kPhotoFlagRawSky promotion, and <2 / uncalibrated cleanup branches.
  {
    constexpr int n_frames = 12;
    std::vector<double> ev_l(n_frames), ev_r(n_frames), times(n_frames);
    for (int f = 0; f < n_frames; ++f) {
      ev_l[size_t(f)] = 0.25 * std::sin(double(f) * 0.6);
      ev_r[size_t(f)] = ev_l[size_t(f)] + 0.10;
      times[size_t(f)] = double(f) * 0.5;
    }
    auto fx = BuildPhotometricFixture(n_frames, ev_l, ev_r, times);
    std::function<fs::path(uint32_t)> dummy = [](uint32_t) { return fs::path{}; };
    Context ctx{fx.scene, fx.model, nullptr, dummy, dummy};
    ctx.rotations = fx.rotations;
    ctx.translations = fx.translations;
    ctx.centers = fx.centers;
    ctx.seconds = fx.seconds;
    ctx.photo_grids = fx.grids;
    ctx.diffuse_grids = fx.grids;
    ctx.photo_data = std::move(fx.views);
    ctx.photo_views.resize(fx.model.images.size());
    ctx.keep_sky = false;  // indoor: verify kPhotoFlagRawSky promotes to kPhotoFlagStatic
    const int gw = ctx.diffuse_grids[0].width, gh = ctx.diffuse_grids[0].height;
    for (const uint32_t id : fx.written) {
      auto& pv = ctx.photo_views[id];
      pv.diffuse_depth_mm = Image::Create(gw, gh, 1, PixelType::U16, true);
      pv.diffuse_bimodal = BitMask2D::Create(gw, gh);
      pv.diffuse_bimodal.Set(gh / 2, gw / 2);
      pv.diffuse_bgr = Image::Create(gw, gh, 3, PixelType::U8, false);
      for (int y = 0; y < gh; ++y) {
        uint8_t* p = pv.diffuse_bgr.Row<uint8_t>(y);
        for (int x = 0; x < gw; ++x) {
          p[3 * x + 0] = 60;   // B
          p[3 * x + 1] = 120;  // G
          p[3 * x + 2] = 180;  // R
        }
      }
      pv.blur_weight = 1.0f;
      ctx.photo_data[id].depth_mm.At<uint16_t>(gh / 2, gw / 2) = 3500;
      // Clear kPhotoFlagStatic on (gh/2, gw/2) and set kPhotoFlagRawSky so !keep_sky promotes it.
      uint8_t& fl = ctx.photo_data[id].flags.At<uint8_t>(gh / 2, gw / 2);
      fl = uint8_t((fl & ~kPhotoFlagStatic) | kPhotoFlagRawSky);
    }

    DetectPhotometricTransients(ctx, fx.written, 2);
    Require(ctx.photo_cal.calibrated, "Compact PhotometricViewData fixture must calibrate");
    for (const uint32_t id : fx.written) {
      const auto& pd = ctx.photo_data[id];
      const auto& pv = ctx.photo_views[id];
      const uint64_t expected_dom_px = CountNonZero(ctx.photo_grids[ctx.model.images[id].camera].domain);
      Require(pd.rgb_srgb_u16.Empty() && pd.flags.Empty(),
              "DetectPhotometricTransients must release calibration rgb_srgb_u16 and flags");
      Require(!pd.depth_mm.Empty() && pd.depth_mm.At<uint16_t>(gh / 2, gw / 2) == 3500,
              "DetectPhotometricTransients must preserve depth_mm for JudgeMovable");
      Require(pv.diffuse_bgr.Empty() && pv.diffuse_bgr.width == 0 && pv.diffuse_bimodal.Empty(),
              "DetectPhotometricTransients must reset diffuse_bgr and free diffuse_bimodal");
      Require(!pv.srgb_cal.Empty() && !pv.diffuse_weight.Empty(),
              "DetectPhotometricTransients must produce srgb_cal and diffuse_weight");
      Require(pv.static_grid_px == expected_dom_px,
              "Indoor !keep_sky must promote kPhotoFlagRawSky pixel into static_grid_px");
      // BGR (60, 120, 180) transformed in-place to RGB must have R > G > B.
      const uint8_t* px = &pv.srgb_cal.At<uint8_t>(gh / 2, gw / 2, 0);
      Require(px[0] > px[1] && px[1] > px[2],
              "In-place diffuse_bgr -> srgb_cal must preserve BGR->RGB channel swap");
      Require(pv.diffuse_weight.At<uint8_t>(gh / 2, gw / 2) == 127,
              "Bimodal cell bit in BitMask2D must halve diffuse_weight (255/2 = 127)");
      Require(pv.diffuse_weight.At<uint8_t>(gh / 2, gw / 2 + 1) == 255,
              "Non-bimodal interior cell must retain full diffuse_weight (255)");
    }

    // 4b) Early-return (< 2 written images) and uncalibrated paths must release transient buffers.
    for (size_t mode = 0; mode < 2; ++mode) {
      auto fx2 = BuildPhotometricFixture(2, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.5});
      if (mode == 1)
        fx2.model.points.clear();  // 2 images with zero tracks -> uncalibrated else branch
      Context c2{fx2.scene, fx2.model, nullptr, dummy, dummy};
      c2.rotations = fx2.rotations;
      c2.translations = fx2.translations;
      c2.centers = fx2.centers;
      c2.seconds = fx2.seconds;
      c2.photo_grids = fx2.grids;
      c2.diffuse_grids = fx2.grids;
      c2.photo_data = std::move(fx2.views);
      c2.photo_views.resize(fx2.model.images.size());
      const std::vector<uint32_t> sub_written =
          (mode == 0) ? std::vector<uint32_t>{0} : std::vector<uint32_t>{0, 1};
      for (const uint32_t id : sub_written) {
        c2.photo_views[id].diffuse_bgr = Image::Create(gw, gh, 3, PixelType::U8, true);
        c2.photo_views[id].diffuse_depth_mm = Image::Create(gw, gh, 1, PixelType::U16, true);
        c2.photo_views[id].diffuse_bimodal = BitMask2D::Create(gw, gh);
      }
      DetectPhotometricTransients(c2, sub_written, 2);
      Require(!c2.photo_cal.calibrated, "Single-frame / trackless fixture must remain uncalibrated");
      for (const uint32_t id : sub_written) {
        Require(c2.photo_data[id].rgb_srgb_u16.Empty() && c2.photo_data[id].flags.Empty() &&
                    c2.photo_views[id].diffuse_bgr.Empty() &&
                    c2.photo_views[id].diffuse_bimodal.Empty() &&
                    c2.photo_views[id].diffuse_depth_mm.Empty(),
                "Uncalibrated / <2-frame DetectPhotometricTransients must release transient buffers");
      }
    }
  }
}

void TestFrontendFusedComposeFullMaskBitExactParity() {
  auto build_circular_domain = [](int w, int h, double cx, double cy, double r) {
    Image dom = Image::Create(w, h, 1, PixelType::U8, true);
    const double r2 = r * r;
    for (int y = 0; y < h; ++y) {
      uint8_t* row = dom.Row<uint8_t>(y);
      const double dy = double(y) - cy;
      for (int x = 0; x < w; ++x) {
        const double dx = double(x) - cx;
        if (dx * dx + dy * dy <= r2)
          row[x] = 255;
      }
    }
    return dom;
  };

  auto verify_case = [](const std::string& label, const Image& domain, const Rect& roi,
                        const Image& transient_full, const Image& sky_full,
                        const Image& movable_full, const Image& mirror_full) {
    const Image ref_t = Resize(transient_full, roi.width, roi.height, ResizeMode::Linear);
    const Image ref_s = Resize(sky_full, roi.width, roi.height, ResizeMode::Linear);
    const Image ref_m = !movable_full.Empty()
                            ? Resize(movable_full, roi.width, roi.height, ResizeMode::Linear)
                            : Image{};
    const Image ref_r = !mirror_full.Empty()
                            ? Resize(mirror_full, roi.width, roi.height, ResizeMode::Linear)
                            : Image{};
    Image ref_mask = domain;
    for (int y = 0; y < roi.height; ++y) {
      uint8_t* dp = ref_mask.Row<uint8_t>(roi.y + y) + roi.x;
      const uint8_t* tp = ref_t.Row<uint8_t>(y);
      const uint8_t* sp = ref_s.Row<uint8_t>(y);
      const uint8_t* mp = ref_m.Empty() ? nullptr : ref_m.Row<uint8_t>(y);
      const uint8_t* rp = ref_r.Empty() ? nullptr : ref_r.Row<uint8_t>(y);
      for (int x = 0; x < roi.width; ++x) {
        if (dp[x] == 0)
          continue;
        if (mp && mp[x] >= 128)
          dp[x] = 64;
        if (rp && rp[x] >= 128)
          dp[x] = 96;
        if (sp[x] >= 128)
          dp[x] = 128;
        if (tp[x] >= 128)
          dp[x] = 0;
      }
    }
    const fs::path dummy_path = "synthetic_mask.gsmk";
    std::vector<uint8_t> ref_bytes;
    EncodeGsmk(ref_mask.View(), ref_bytes, dummy_path);

    std::vector<uint8_t> fused_bytes;
    ComposeFullMaskAndEncodeGsmk(transient_full.View(), sky_full.View(), movable_full.View(),
                                 mirror_full.View(), domain, roi, fused_bytes, dummy_path);

    const Image dec_ref = DecodeGsmk(ref_bytes, ImageReadMode::Gray, dummy_path);
    const Image dec_fused = DecodeGsmk(fused_bytes, ImageReadMode::Gray, dummy_path);
    Require(dec_ref.width == dec_fused.width && dec_ref.height == dec_fused.height &&
                dec_fused.channels == 1 && dec_fused.type == PixelType::U8,
            label + ": decoded GSMK dimensions mismatch");
    Require(dec_ref.bytes.size() == dec_fused.bytes.size(),
            label + ": decoded byte size mismatch");
    size_t diff_pixels = 0;
    for (size_t i = 0; i < dec_ref.bytes.size(); ++i) {
      if (dec_ref.bytes[i] != dec_fused.bytes[i])
        ++diff_pixels;
    }
    Require(diff_pixels == 0 &&
                std::memcmp(dec_ref.bytes.data(), dec_fused.bytes.data(), dec_ref.bytes.size()) == 0,
            label + ": pixel parity mismatch, differing pixels=" + std::to_string(diff_pixels));
    Require(fused_bytes == ref_bytes,
            label + ": encoded GSMK byte stream differs from reference EncodeGsmk");
  };

  auto fill_synthetic_masks = [](int sw, int sh, uint32_t seed, Image& transient, Image& sky,
                                 Image& movable, Image& mirror) {
    transient = Image::Create(sw, sh, 1, PixelType::U8, true);
    sky = Image::Create(sw, sh, 1, PixelType::U8, true);
    movable = Image::Create(sw, sh, 1, PixelType::U8, true);
    mirror = Image::Create(sw, sh, 1, PixelType::U8, true);
    std::mt19937 rng(seed);
    // Leave rows [0, 30) and [sh-30, sh) empty on all channels, and leave interior gap rows.
    for (int y = 30; y < sh - 30; ++y) {
      if (y >= 200 && y < 260)
        continue;
      for (int x = 10; x < sw - 10; ++x) {
        // Sky occupies upper band with thin 1-px spire lines and ragged edge.
        if (y < sh / 2 && (x == 120 || y == 85 || (x + y) % 17 == 0 || (x > 250 && x < 700)))
          sky.At<uint8_t>(y, x) = 255;
        // Movable and mirror overlap intentionally across boundary band to verify precedence.
        if (y >= 150 && y < 520 && x >= 180 && x < 620) {
          if (y == 310 || x == 400 || (x < 480 && y < 410))
            movable.At<uint8_t>(y, x) = 255;
          if (x >= 350 && x < 600 && y >= 280 && y < 500 && ((x + y) % 5 != 0))
            mirror.At<uint8_t>(y, x) = 255;
        }
        // Transient overlaps all classes plus 1-px diagonal line.
        if ((x >= 300 && x < 420 && y >= 100 && y < 460) || x == y ||
            (y == sh / 2 + 40 && x % 3 == 0))
          transient.At<uint8_t>(y, x) = 255;
      }
    }
    // Stress rounding thresholds around 127/128 with non-binary grayscale edge pixels.
    for (int y = 600; y < std::min(sh - 30, 720); ++y) {
      for (int x = 200; x < std::min(sw - 10, 420); ++x) {
        transient.At<uint8_t>(y, x) = uint8_t(rng() % 256);
        sky.At<uint8_t>(y, x) = uint8_t(rng() % 256);
        movable.At<uint8_t>(y, x) = uint8_t(rng() % 256);
        mirror.At<uint8_t>(y, x) = uint8_t(rng() % 256);
      }
    }
  };

  // Case 1: 3600x3600 square circular domain + cropped ROI + 1008x1008 synthetic masks.
  {
    const Image dom = build_circular_domain(3600, 3600, 1796.0, 1803.0, 1690.0);
    const Rect roi{180, 150, 3240, 3300};
    Image tr, sk, mv, mr;
    fill_synthetic_masks(1008, 1008, 1001u, tr, sk, mv, mr);
    verify_case("3600x3600_cropped_roi_all_classes", dom, roi, tr, sk, mv, mr);
  }

  // Case 2: 3000x4000 non-square circular domain + cropped ROI + 1008x756 non-square masks,
  // testing both empty and populated optional movable/mirror inputs.
  {
    const Image dom = build_circular_domain(3000, 4000, 1500.0, 2000.0, 1420.0);
    const Rect roi{140, 320, 2720, 3360};
    Image tr, sk, mv, mr;
    fill_synthetic_masks(1008, 756, 2002u, tr, sk, mv, mr);
    verify_case("3000x4000_cropped_roi_all_classes", dom, roi, tr, sk, mv, mr);
    verify_case("3000x4000_cropped_roi_empty_opt", dom, roi, tr, sk, Image{}, Image{});
  }

  // Case 3: All-zero masks -> fast zero-row skip path matches domain verbatim.
  {
    const Image dom = build_circular_domain(1200, 1000, 600.0, 500.0, 460.0);
    const Rect roi{100, 60, 1000, 880};
    const Image z = Image::Create(504, 504, 1, PixelType::U8, true);
    verify_case("all_zero_masks", dom, roi, z, z, z, z);
  }

  // Case 4: Full-image ROI and 1:1 source size edge case.
  {
    const Image dom = build_circular_domain(512, 384, 256.0, 192.0, 190.0);
    const Rect roi{0, 0, 512, 384};
    Image tr, sk, mv, mr;
    fill_synthetic_masks(512, 384, 4004u, tr, sk, mv, mr);
    verify_case("same_size_full_roi", dom, roi, tr, sk, mv, mr);
  }
}

void TestGpuPhotometricNormalizeAndSupervisionDownsampleParity() {
  TempDirGuard tmp("gpu_photo_norm_parity");
  auto make_synthetic_rgb = [](int w, int h) {
    Image rgb = Image::Create(w, h, 3, PixelType::U8, false);
    std::mt19937 rng(70707u);
    for (int y = 0; y < h; ++y) {
      uint8_t* row = rgb.Row<uint8_t>(y);
      for (int x = 0; x < w; ++x) {
        uint8_t r = 0, g = 0, b = 0;
        if (y < h / 6 && x < w / 3) {
          // Underexposed black crush region (Y <= 0.05) -> photometric blind dark
          r = uint8_t((x + y) % 10);
          g = uint8_t((x + 2 * y) % 10);
          b = uint8_t((2 * x + y) % 10);
        } else if (y < h / 6 && x >= w / 3 && x < (2 * w) / 3) {
          // Saturated white highlight region (RGB >= 250) -> highlight-safe WB + soft-knee
          r = uint8_t(250 + (x % 6));
          g = uint8_t(251 + (y % 5));
          b = uint8_t(250 + ((x + y) % 6));
        } else if (y < h / 6) {
          // Warm saturated near-clip region (testing soft-knee compression per channel)
          r = uint8_t(242 + (x % 14));
          g = uint8_t(232 + (y % 20));
          b = uint8_t(224 + ((x ^ y) % 24));
        } else if (y >= h / 6 && y < h / 2) {
          // Smooth multi-channel gradients
          r = uint8_t((x * 255) / std::max(1, w - 1));
          g = uint8_t((y * 255) / std::max(1, h - 1));
          b = uint8_t(((x + y) * 255) / std::max(1, w + h - 2));
        } else {
          // Textured multi-frequency natural-like detail (smoothly varying chroma + mid-contrast
          // patches, avoiding synthetic 200-LSB single-pixel rectangular step walls that distort
          // libjpeg-turbo vs nvJPEG 4:2:0 DCT quantization rounding comparisons).
          const double fx = double(x) / double(std::max(1, w - 1));
          const double fy = double(y) / double(std::max(1, h - 1));
          const double low_r = 128.0 + 70.0 * std::sin(fx * 11.0 + 0.3) * std::cos(fy * 9.0);
          const double low_g = 128.0 + 68.0 * std::cos(fx * 8.0) * std::sin(fy * 12.0 + 0.5);
          const double low_b = 128.0 + 66.0 * std::sin(fx * 7.0 + fy * 10.0);
          const double wave = 16.0 * std::sin(double(x) * 0.14) * std::cos(double(y) * 0.11);
          const int n = int(std::lround(wave)) + int(rng() % 5) - 2;
          r = uint8_t(std::clamp(int(std::lround(low_r)) + n, 0, 255));
          g = uint8_t(std::clamp(int(std::lround(low_g)) + n, 0, 255));
          b = uint8_t(std::clamp(int(std::lround(low_b)) + (n / 2), 0, 255));
        }
        row[3 * x + 0] = r;
        row[3 * x + 1] = g;
        row[3 * x + 2] = b;
      }
    }
    return rgb;
  };

  auto write_jpeg_with_markers = [](const fs::path& path, const Image& rgb, int quality,
                                    const std::array<int, 3>& h_samp,
                                    const std::array<int, 3>& v_samp, double ev,
                                    const std::vector<uint8_t>& app2_payload,
                                    const std::vector<uint8_t>& com_payload) {
    // Write EXIF-bearing stub, then raw JPEG via CPU codec, then splice EXIF + APP2 + COM.
    const fs::path raw_path = path.string() + ".raw.jpg";
    Image bgr = SwapRedBlue(rgb);
    WriteImage(raw_path, bgr, quality);
    std::vector<uint8_t> raw_bytes;
    {
      std::ifstream in(raw_path, std::ios::binary);
      raw_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    std::error_code ec;
    fs::remove(raw_path, ec);

    // Re-encode with desired chroma subsampling using NvJpegPool CPU or GPU path via header scan.
    JpegHeaderScan hdr{};
    hdr.width = rgb.width;
    hdr.height = rgb.height;
    hdr.components = 3;
    hdr.h_samp = h_samp;
    hdr.v_samp = v_samp;
    hdr.supported_by_nvjpeg_encode = true;
    // Build EXIF APP1 bytes from helper.
    const fs::path exif_tmp = path.string() + ".exif.jpg";
    WriteTestExifJpeg(exif_tmp, ev);
    std::vector<uint8_t> exif_file;
    {
      std::ifstream in(exif_tmp, std::ios::binary);
      exif_file.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    fs::remove(exif_tmp, ec);
    Require(exif_file.size() > 8 && exif_file[2] == 0xFF && exif_file[3] == 0xE1,
            "Unexpected synthetic EXIF marker layout");
    const size_t exif_seg_len = (size_t(exif_file[4]) << 8) | size_t(exif_file[5]);
    std::vector<uint8_t> exif_payload(exif_file.begin() + 6,
                                      exif_file.begin() + 4 + std::ptrdiff_t(exif_seg_len));

    std::vector<JpegAppMarker> non_exif_markers;
    non_exif_markers.push_back({0xE2, app2_payload});
    non_exif_markers.push_back({0xFE, com_payload});

    DeviceBuffer d_rgb(rgb.ByteSize());
    CopyH2D(d_rgb.data, rgb.bytes.data(), rgb.ByteSize());
    NvJpegPool enc_pool(1);
    auto slot = enc_pool.AcquireSlot();
    std::vector<uint8_t> encoded;
    enc_pool.EncodeFromDeviceRgb(*slot, static_cast<const uint8_t*>(d_rgb.data), rgb.width,
                                 rgb.height, quality, hdr, encoded);
    SynchronizeStream(slot.Stream());
    std::vector<uint8_t> with_non_exif;
    SpliceNonExifMarkersIntoJpeg(encoded, non_exif_markers, with_non_exif);
    // Prepend EXIF APP1 right after SOI (FF D8) so the synthetic source JPEG carries real EXIF EV.
    Require(with_non_exif.size() >= 2 && with_non_exif[0] == 0xFF && with_non_exif[1] == 0xD8,
            "Unexpected JPEG SOI header");
    std::vector<uint8_t> with_markers;
    with_markers.reserve(with_non_exif.size() + 4 + exif_payload.size());
    with_markers.push_back(0xFF);
    with_markers.push_back(0xD8);
    with_markers.push_back(0xFF);
    with_markers.push_back(0xE1);
    const uint16_t exif_len_be = uint16_t(exif_payload.size() + 2);
    with_markers.push_back(uint8_t((exif_len_be >> 8) & 0xFFu));
    with_markers.push_back(uint8_t(exif_len_be & 0xFFu));
    with_markers.insert(with_markers.end(), exif_payload.begin(), exif_payload.end());
    with_markers.insert(with_markers.end(), with_non_exif.begin() + 2, with_non_exif.end());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    Require(bool(out), "Failed to write test source JPEG");
    out.write(reinterpret_cast<const char*>(with_markers.data()),
              std::streamsize(with_markers.size()));
    out.close();
    Require(bool(out) && ReadJpegExifEv(path).has_value(),
            "Synthetic source JPEG must contain readable EXIF EV");
  };

  auto compute_psnr = [](const Image& a, const Image& b) {
    Require(a.width == b.width && a.height == b.height && a.channels == 3 && b.channels == 3,
            "PSNR dimension mismatch");
    double sse = 0.0;
    const size_t n = a.bytes.size();
    for (size_t i = 0; i < n; ++i) {
      const double d = double(a.bytes[i]) - double(b.bytes[i]);
      sse += d * d;
    }
    if (sse <= 0.0)
      return 120.0;
    const double mse = sse / double(n);
    return 10.0 * std::log10((255.0 * 255.0) / mse);
  };

  // 1) Pixel math parity (1024x768 -> crop 912x672, 3-ch KB8 vignetting, EV=-0.25, WB={1.12,1,0.87})
  //    in BOTH VignettingMap and VignettingLut modes, plus end-to-end GPU JPEG export parity.
  const std::vector<uint8_t> app2_payload{'I', 'C', 'C', '_', 'P', 'R', 'O', 'F', 'I', 'L', 'E',
                                          0,   1,   1,   0,   0x42, 0x77, 0x99};
  const std::vector<uint8_t> com_payload{'G', 'S', '-', 'C', 'O', 'M', '-', 'T', 'E', 'S', 'T'};

  for (const bool use_444 : {false, true}) {
    const int w = 1024, h = 768;
    const CropWindow win{48, 32, 912, 672};
    Camera cam;
    cam.label = "L";
    cam.width = w;
    cam.height = h;
    cam.params = {360.0, 355.0, 510.0, 386.0, 0.04, -0.015, 0.002, -0.0003};

    PhotometricCorrection corr;
    corr.source_camera = cam;
    corr.vig_coeffs_rgb = {{{-0.42, 0.08, -0.02}, {-0.38, 0.06, -0.01}, {-0.46, 0.10, -0.03}}};
    corr.wb_gains = {1.12, 1.0, 0.87};
    corr.pixel_ev_shift = -0.25;

    const Image src_rgb = make_synthetic_rgb(w, h);
    const fs::path src_jpg = tmp.path / (use_444 ? "src_444.jpg" : "src_420.jpg");
    const std::array<int, 3> hs = use_444 ? std::array<int, 3>{1, 1, 1} : std::array<int, 3>{2, 1, 1};
    const std::array<int, 3> vs = use_444 ? std::array<int, 3>{1, 1, 1} : std::array<int, 3>{2, 1, 1};
    write_jpeg_with_markers(src_jpg, src_rgb, 95, hs, vs, -0.5, app2_payload, com_payload);

    const VignettingLut vig_lut = BuildVignettingLut(cam, corr.vig_coeffs_rgb);
    const VignettingMap vig_map = BuildVignettingMap(cam, corr.vig_coeffs_rgb, win, &vig_lut);

    // CPU reference normalized export & hot RGB capture
    Image ref_norm_rgb;
    const fs::path cpu_jpg = tmp.path / (use_444 ? "cpu_444.jpg" : "cpu_420.jpg");
    ExportNormalizedJpeg(src_jpg, cpu_jpg, win, corr, 95, &vig_lut, &vig_map,
                         [&](ImageView v) {
                           ref_norm_rgb = Image::Create(v.width, v.height, 3, PixelType::U8, false);
                           std::memcpy(ref_norm_rgb.bytes.data(), v.data, v.ByteSize());
                         });
    Require(!ref_norm_rgb.Empty() && !ReadJpegExifEv(cpu_jpg).has_value(),
            "CPU reference ExportNormalizedJpeg failed");

    // Same-input RGB math parity: decode CPU reference JPEG input identically for CPU vs GPU.
    // Run CPU ExportNormalizedJpeg math on decoded src_jpg bytes (matches ref_norm_rgb directly).
    const Image decoded_src = ReadImage(src_jpg, ImageReadMode::ColorRgb);
    DeviceBuffer d_src_exact(decoded_src.ByteSize());
    DeviceBuffer d_norm_out(size_t(win.width) * size_t(win.height) * 3);
    CopyH2D(d_src_exact.data, decoded_src.bytes.data(), decoded_src.ByteSize());
    PhotometricNormTables tables;
    ComputeStream stream;

    for (const bool force_lut : {false, true}) {
      const GpuVignettingData gpu_vig =
          BuildGpuVignettingData(cam, vig_lut, force_lut ? nullptr : &vig_map);
      Require(force_lut ? (!gpu_vig.HasMap() && gpu_vig.HasLut()) : gpu_vig.HasMap(),
              "GpuVignettingData mode selection mismatch");
      LaunchPhotometricNormalizeCuda(
          static_cast<const uint8_t*>(d_src_exact.data), w, h, win.x, win.y, win.width, win.height,
          gpu_vig, tables, corr.wb_gains, corr.pixel_ev_shift,
          static_cast<uint8_t*>(d_norm_out.data), stream.Handle());
      std::vector<uint8_t> got_norm(d_norm_out.bytes);
      CopyD2HAsync(got_norm.data(), d_norm_out.data, d_norm_out.bytes, stream.Handle());
      stream.Synchronize();

      int max_abs_diff = 0;
      for (size_t i = 0; i < got_norm.size(); ++i) {
        const int d = std::abs(int(got_norm[i]) - int(ref_norm_rgb.bytes[i]));
        max_abs_diff = std::max(max_abs_diff, d);
      }
      Require(max_abs_diff <= 1,
              std::string("GPU photometric normalize parity exceeded 1 LSB (mode=") +
                  (force_lut ? "lut" : "map") + ", sub=" + (use_444 ? "444" : "420") +
                  ", max_diff=" + std::to_string(max_abs_diff) + ")");
    }

    // End-to-end GPU normalized JPEG export: nvJPEG decode -> GPU normalize -> nvJPEG encode + splice
    std::vector<uint8_t> src_bytes;
    {
      std::ifstream in(src_jpg, std::ios::binary);
      src_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const JpegHeaderScan hdr = ScanJpegHeaderAndMarkers(src_bytes.data(), src_bytes.size());
    NvJpegPool pool(1);
    auto slot = pool.AcquireSlot();
    int dec_w = 0, dec_h = 0;
    uint8_t* d_dec_rgb = nullptr;
    const bool dec_gpu =
        pool.DecodeToDeviceRgb(*slot, src_bytes.data(), src_bytes.size(), dec_w, dec_h, d_dec_rgb);
    Require(dec_gpu && dec_w == w && dec_h == h, "Expected nvJPEG GPU decode on synthetic JPEG");

    const GpuVignettingData gpu_vig = BuildGpuVignettingData(cam, vig_lut, &vig_map);
    LaunchPhotometricNormalizeCuda(
        d_dec_rgb, dec_w, dec_h, win.x, win.y, win.width, win.height, gpu_vig, tables,
        corr.wb_gains, corr.pixel_ev_shift, static_cast<uint8_t*>(d_norm_out.data), slot.Stream());
    std::vector<uint8_t> gpu_jpeg;
    const bool enc_gpu =
        pool.EncodeFromDeviceRgb(*slot, static_cast<const uint8_t*>(d_norm_out.data), win.width,
                                 win.height, 95, hdr, gpu_jpeg);
    SynchronizeStream(slot.Stream());
    Require(enc_gpu, "Expected nvJPEG GPU encode on synthetic JPEG");

    const fs::path gpu_jpg = tmp.path / (use_444 ? "gpu_444.jpg" : "gpu_420.jpg");
    {
      std::ofstream out(gpu_jpg, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(gpu_jpeg.data()), std::streamsize(gpu_jpeg.size()));
    }
    Require(!ReadJpegExifEv(gpu_jpg).has_value(), "GPU normalized JPEG must strip EXIF APP1");
    const JpegHeaderScan out_hdr = ScanJpegHeaderAndMarkers(gpu_jpeg.data(), gpu_jpeg.size());
    Require(out_hdr.width == win.width && out_hdr.height == win.height &&
                out_hdr.h_samp == hdr.h_samp && out_hdr.v_samp == hdr.v_samp,
            "GPU normalized JPEG chroma subsampling or dimensions mismatch");
    bool found_app2 = false, found_com = false;
    for (const auto& m : out_hdr.non_exif_markers) {
      if (m.marker == 0xE2 && m.data == app2_payload)
        found_app2 = true;
      if (m.marker == 0xFE && m.data == com_payload)
        found_com = true;
    }
    Require(found_app2 && found_com, "GPU normalized JPEG must preserve APP2 and COM markers");

    const Image cpu_dec = ReadImage(cpu_jpg, ImageReadMode::ColorRgb);
    const Image gpu_dec = ReadImage(gpu_jpg, ImageReadMode::ColorRgb);
    const double psnr_cpu = compute_psnr(ref_norm_rgb, cpu_dec);
    const double psnr_gpu = compute_psnr(ref_norm_rgb, gpu_dec);
    const double delta_psnr = std::abs(psnr_gpu - psnr_cpu);
    double sum_abs = 0.0;
    for (size_t i = 0; i < cpu_dec.bytes.size(); ++i)
      sum_abs += std::abs(double(gpu_dec.bytes[i]) - double(cpu_dec.bytes[i]));
    const double mean_abs = sum_abs / double(cpu_dec.bytes.size());
    Require(delta_psnr < 0.05 && mean_abs < 0.5,
            "End-to-end GPU normalized JPEG parity failed (delta_psnr=" +
                std::to_string(delta_psnr) + " dB, mean_abs=" + std::to_string(mean_abs) +
                " LSB, sub=" + (use_444 ? "444" : "420") + ")");
  }

  // 2) GPU 1008x1008 supervision input + 1024-grid photometric-blind mask parity (downsample case
  //    1280x960 letterboxed -> 1008x1008 & 1024x768 grid, plus direct 1200x1184 -> 1008x1008).
  for (const auto& [sw, sh, gw, gh] :
       std::vector<std::tuple<int, int, int, int>>{{1280, 960, 1024, 768}, {1200, 1184, 1024, 1010}}) {
    const Image rgb = make_synthetic_rgb(sw, sh);
    const SquareInputTransform tr = PlanSquareInputTransform(sw, sh, 1008);
    Image ref_prepared, ref_grid;
    if (!tr.letterboxed) {
      ResizeDualAreaRgbU8(rgb, 1008, 1008, gw, gh, ref_prepared, ref_grid);
    } else {
      Image ref_content;
      ResizeDualAreaRgbU8(rgb, tr.content_w, tr.content_h, gw, gh, ref_content, ref_grid);
      ref_prepared = Image::Create(1008, 1008, 3, PixelType::U8, false);
      std::memset(ref_prepared.bytes.data(), 128, ref_prepared.bytes.size());
      const size_t row_bytes = size_t(tr.content_w) * 3;
      for (int y = 0; y < tr.content_h; ++y)
        std::memcpy(ref_prepared.Row<uint8_t>(tr.pad_y + y) + size_t(tr.pad_x) * 3,
                    ref_content.Row<uint8_t>(y), row_bytes);
    }
    const Image ref_blind = BuildPhotometricBlindMask(ref_grid);
    const size_t grid_px = size_t(gw) * size_t(gh);
    const size_t packed_bytes = (grid_px + 7) / 8;

    DeviceBuffer d_src(rgb.ByteSize());
    DeviceBuffer d_prep(1008u * 1008u * 3u);
    DeviceBuffer d_grid(grid_px * 3u);
    DeviceBuffer d_packed(packed_bytes);
    CopyH2D(d_src.data, rgb.bytes.data(), rgb.ByteSize());
    ComputeStream stream;
    LaunchCropResizeAreaRgbCuda(static_cast<const uint8_t*>(d_src.data), sw, sh, 0, 0, sw, sh,
                                1008, 1008, tr.pad_x, tr.pad_y, tr.content_w, tr.content_h, true,
                                false, static_cast<uint8_t*>(d_prep.data), stream.Handle());
    LaunchCropResizeAreaRgbCuda(static_cast<const uint8_t*>(d_src.data), sw, sh, 0, 0, sw, sh, gw,
                                gh, 0, 0, gw, gh, false, false,
                                static_cast<uint8_t*>(d_grid.data), stream.Handle());
    LaunchBuildPhotometricBlindMaskPackedCuda(static_cast<const uint8_t*>(d_grid.data), gw, gh,
                                              static_cast<uint8_t*>(d_packed.data),
                                              stream.Handle());

    std::vector<uint8_t> got_prep(d_prep.bytes);
    std::vector<uint8_t> got_grid(d_grid.bytes);
    std::vector<uint8_t> got_packed(packed_bytes);
    CopyD2HAsync(got_prep.data(), d_prep.data, d_prep.bytes, stream.Handle());
    CopyD2HAsync(got_grid.data(), d_grid.data, d_grid.bytes, stream.Handle());
    CopyD2HAsync(got_packed.data(), d_packed.data, packed_bytes, stream.Handle());
    stream.Synchronize();

    int max_prep_diff = 0;
    for (size_t i = 0; i < got_prep.size(); ++i)
      max_prep_diff = std::max(max_prep_diff, std::abs(int(got_prep[i]) - int(ref_prepared.bytes[i])));
    Require(max_prep_diff <= 1,
            "GPU supervision prepared RGB exceeded 1 LSB (max_diff=" +
                std::to_string(max_prep_diff) + ")");
    int max_grid_diff = 0;
    for (size_t i = 0; i < got_grid.size(); ++i)
      max_grid_diff = std::max(max_grid_diff, std::abs(int(got_grid[i]) - int(ref_grid.bytes[i])));
    Require(max_grid_diff <= 1,
            "GPU supervision grid RGB exceeded 1 LSB (max_diff=" + std::to_string(max_grid_diff) +
                ")");

    size_t match_bits = 0;
    for (size_t i = 0; i < grid_px; ++i) {
      const bool ref_bit = ref_blind.bytes[i] != 0;
      const bool gpu_bit = (got_packed[i >> 3] & uint8_t(1u << (i & 7))) != 0;
      if (ref_bit == gpu_bit)
        ++match_bits;
    }
    const double bit_parity = double(match_bits) / double(grid_px);
    Require(bit_parity >= 0.999,
            "GPU photometric blind mask bit parity below 99.9% (got=" +
                std::to_string(bit_parity) + ")");

    // Verify SupervisionPhotoSink::RecordPrecomputed accepts GPU outputs directly.
    Camera sc;
    sc.label = "L";
    sc.width = gw;
    sc.height = gh;
    sc.params = {360.0, 360.0, double(gw) * 0.5, double(gh) * 0.5, 0.0, 0.0, 0.0, 0.0};
    SupervisionPhotoSink sink(tmp.path / ("sup_" + std::to_string(sw) + ".bin"), 1008, {sc, sc}, 2);
    sink.RecordPrecomputed(0, tr, ImageView{got_prep.data(), 1008, 1008, 3, PixelType::U8},
                           got_packed);
    auto finished = sink.Finish();
    Require(finished.records[0].valid && finished.records[0].blind_bytes == packed_bytes &&
                finished.records[0].prepared_bytes == got_prep.size(),
            "SupervisionPhotoSink::RecordPrecomputed metadata mismatch");
  }

  // 3) RawJpegMemoryCache sanity: inactive passthrough, active hit/miss, budget bound, Clear().
  {
    const fs::path cache_file = tmp.path / "cached.bin";
    const std::vector<uint8_t> payload{1, 2, 3, 4, 5, 6, 7, 8};
    {
      std::ofstream out(cache_file, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    }
    Require(ReadImageBytesCached(cache_file) == payload, "Inactive cache must read directly");
    {
      ScopedRawJpegCache scoped(64);
      const auto a = ReadImageBytesCached(cache_file);
      const auto b = ReadImageBytesCached(cache_file);
      Require(a == payload && b == payload, "Cached byte read mismatch");
      Require(scoped.Cache().Misses() == 1 && scoped.Cache().Hits() == 1 &&
                  scoped.Cache().UsedBytes() == payload.size(),
              "RawJpegMemoryCache hit/miss/used accounting mismatch");
      ClearActiveRawJpegCache();
      Require(scoped.Cache().UsedBytes() == 0 && scoped.Cache().EntryCount() == 0,
              "ClearActiveRawJpegCache must release entries immediately");
    }
    {
      ScopedRawJpegCache tiny(4);  // smaller than payload -> never caches
      const auto c = ReadImageBytesCached(cache_file);
      Require(c == payload && tiny.Cache().UsedBytes() == 0 && tiny.Cache().EntryCount() == 0,
              "Bounded RawJpegMemoryCache must not exceed budget");
    }
  }

  // 4) StaticMasks Pass 1 fused multi-scale downsample + GPU sharpness_p80 parity.
  {
    const int sw = 1280, sh = 960;
    const int dw = 480, dh = 360;
    const int pw = 320, ph = 240;
    const int qw = sw / 4, qh = sh / 4;
    // Build a high-contrast sharp edge + texture image so plenty of edges exceed cgrad > 0.12.
    Image rgb = Image::Create(sw, sh, 3, PixelType::U8, false);
    for (int y = 0; y < sh; ++y) {
      uint8_t* row = rgb.Row<uint8_t>(y);
      for (int x = 0; x < sw; ++x) {
        const bool stripe = (((x / 12) + (y / 16)) & 1) != 0;
        const bool fine = (((x / 4) ^ (y / 4)) & 1) != 0;
        const uint8_t base = stripe ? (fine ? 210u : 175u) : (fine ? 60u : 25u);
        row[3 * x + 0] = uint8_t(std::min(255, int(base) + (x % 15)));
        row[3 * x + 1] = base;
        row[3 * x + 2] = uint8_t(std::max(0, int(base) - (y % 13)));
      }
    }
    const int valid_w = (qw - 5) / 2;
    const int valid_h = (qh - 5) / 2;
    const size_t bit_bytes = (size_t(valid_w) * size_t(valid_h) + 7u) / 8u;
    std::vector<uint8_t> valid_bits(bit_bytes, 0u);
    for (int ly = 0; ly < valid_h; ++ly) {
      for (int lx = 0; lx < valid_w; ++lx) {
        // Mask out a border strip and an interior diagonal hole to test masking parity.
        const bool inside = (lx >= 4 && lx < valid_w - 4 && ly >= 3 && ly < valid_h - 3) &&
                            ((lx + ly) % 17 != 0);
        if (inside) {
          const size_t bi = size_t(ly) * size_t(valid_w) + size_t(lx);
          valid_bits[bi >> 3] |= uint8_t(1u << (bi & 7));
        }
      }
    }

    DeviceBuffer d_src(rgb.ByteSize());
    DeviceBuffer d_diff(size_t(dw) * size_t(dh) * 3u);
    DeviceBuffer d_photo(size_t(pw) * size_t(ph) * 3u);
    DeviceBuffer d_qgray(size_t(qw) * size_t(qh));
    DeviceBuffer d_bits(bit_bytes);
    DeviceBuffer d_hist(kSharpnessHistScratchBytes);
    DeviceBuffer d_out(sizeof(GpuSharpnessResult));
    CopyH2D(d_src.data, rgb.bytes.data(), rgb.ByteSize());
    CopyH2D(d_bits.data, valid_bits.data(), bit_bytes);

    ComputeStream stream;
    LaunchStaticMasksPass1DownsampleAndSharpnessCuda(
        static_cast<const uint8_t*>(d_src.data), sw, sh, dw, dh, pw, ph, qw, qh,
        static_cast<uint8_t*>(d_diff.data), static_cast<uint8_t*>(d_photo.data),
        static_cast<uint8_t*>(d_qgray.data), static_cast<const uint8_t*>(d_bits.data), valid_w,
        valid_h, 256, static_cast<uint32_t*>(d_hist.data),
        static_cast<GpuSharpnessResult*>(d_out.data), stream.Handle());
    std::vector<uint8_t> got_diff(d_diff.bytes);
    std::vector<uint8_t> got_photo(d_photo.bytes);
    std::vector<uint8_t> got_qgray(d_qgray.bytes);
    GpuSharpnessResult got_sharp{};
    CopyD2HAsync(got_diff.data(), d_diff.data, d_diff.bytes, stream.Handle());
    CopyD2HAsync(got_photo.data(), d_photo.data, d_photo.bytes, stream.Handle());
    CopyD2HAsync(got_qgray.data(), d_qgray.data, d_qgray.bytes, stream.Handle());
    CopyD2HAsync(&got_sharp, d_out.data, sizeof(got_sharp), stream.Handle());
    stream.Synchronize();

    const Image bgr = SwapRedBlue(rgb);
    const Image ref_diff = Resize(bgr, dw, dh, ResizeMode::Area);
    const Image ref_photo = Resize(bgr, pw, ph, ResizeMode::Area);
    int max_diff_d = 0, max_diff_p = 0;
    for (size_t i = 0; i < got_diff.size(); ++i)
      max_diff_d = std::max(max_diff_d, std::abs(int(got_diff[i]) - int(ref_diff.bytes[i])));
    for (size_t i = 0; i < got_photo.size(); ++i)
      max_diff_p = std::max(max_diff_p, std::abs(int(got_photo[i]) - int(ref_photo.bytes[i])));
    Require(max_diff_d <= 1 && max_diff_p <= 1,
            "StaticMasks Pass 1 fused downsample exceeded 1 LSB (diff=" +
                std::to_string(max_diff_d) + ", photo=" + std::to_string(max_diff_p) + ")");

    // Exact CPU reference sharpness loop on the same 1/4 grayscale bytes & validity lattice.
    std::vector<float> ratios;
    for (int ly = 0; ly < valid_h; ++ly) {
      const int y = 3 + 2 * ly;
      for (int lx = 0; lx < valid_w; ++lx) {
        const size_t bi = size_t(ly) * size_t(valid_w) + size_t(lx);
        if ((valid_bits[bi >> 3] & uint8_t(1u << (bi & 7))) == 0u)
          continue;
        const int x = 3 + 2 * lx;
        const float center = float(got_qgray[size_t(y) * size_t(qw) + size_t(x)]) * (1.0f / 255.0f);
        if (center >= 0.92f)
          continue;
        const float cgrad = std::max(
            std::abs(float(got_qgray[size_t(y) * size_t(qw) + size_t(x + 3)]) * (1.0f / 255.0f) -
                     float(got_qgray[size_t(y) * size_t(qw) + size_t(x - 3)]) * (1.0f / 255.0f)),
            std::abs(float(got_qgray[size_t(y + 3) * size_t(qw) + size_t(x)]) * (1.0f / 255.0f) -
                     float(got_qgray[size_t(y - 3) * size_t(qw) + size_t(x)]) * (1.0f / 255.0f)));
        if (cgrad <= 0.12f)
          continue;
        const float fgrad = std::max(
            std::abs(float(got_qgray[size_t(y) * size_t(qw) + size_t(x + 1)]) * (1.0f / 255.0f) -
                     float(got_qgray[size_t(y) * size_t(qw) + size_t(x - 1)]) * (1.0f / 255.0f)),
            std::abs(float(got_qgray[size_t(y + 1) * size_t(qw) + size_t(x)]) * (1.0f / 255.0f) -
                     float(got_qgray[size_t(y - 1) * size_t(qw) + size_t(x)]) * (1.0f / 255.0f)));
        ratios.push_back(fgrad / (cgrad + 1e-4f));
      }
    }
    Require(ratios.size() >= 256 && got_sharp.edge_count == uint32_t(ratios.size()),
            "GPU sharpness edge count mismatch (gpu=" + std::to_string(got_sharp.edge_count) +
                ", cpu=" + std::to_string(ratios.size()) + ")");
    const size_t q80 =
        std::min(ratios.size() - 1, size_t(std::floor(0.80 * double(ratios.size() - 1))));
    std::nth_element(ratios.begin(), ratios.begin() + std::ptrdiff_t(q80), ratios.end());
    const float ref_p80 = ratios[q80];
    Require(std::abs(got_sharp.sharpness_p80 - ref_p80) <= 0.002f,
            "GPU sharpness_p80 parity failed (gpu=" + std::to_string(got_sharp.sharpness_p80) +
                ", cpu=" + std::to_string(ref_p80) + ")");

    // Verify below-min_edges returns -1.0f with exact edge_count.
    LaunchStaticMasksPass1DownsampleAndSharpnessCuda(
        static_cast<const uint8_t*>(d_src.data), sw, sh, dw, dh, pw, ph, qw, qh,
        static_cast<uint8_t*>(d_diff.data), static_cast<uint8_t*>(d_photo.data),
        static_cast<uint8_t*>(d_qgray.data), static_cast<const uint8_t*>(d_bits.data), valid_w,
        valid_h, int(ratios.size()) + 1, static_cast<uint32_t*>(d_hist.data),
        static_cast<GpuSharpnessResult*>(d_out.data), stream.Handle());
    GpuSharpnessResult below_sharp{};
    CopyD2HAsync(&below_sharp, d_out.data, sizeof(below_sharp), stream.Handle());
    stream.Synchronize();
    Require(below_sharp.sharpness_p80 == -1.0f && below_sharp.edge_count == uint32_t(ratios.size()),
            "GPU sharpness below min_edges must return -1.0f with exact edge count");
  }
}

void TestSupervisionWritePoolDrainAllNeverDropsLastResultOrError() {
  // 1) Deterministic reproduction of the DrainAll unlock-window race:
  //    While DrainAll's consume() runs on item 0 (mutex unlocked), the final worker finishes
  //    item 1, appends it to completed_, and decrements in_flight_ to 0. DrainAll must still
  //    consume item 1 rather than breaking early on in_flight_ == 0.
  for (int trial = 0; trial < 32; ++trial) {
    BoundedResultPool<int> pool(2, 4);
    std::promise<void> release_last;
    std::shared_future<void> wait_last = release_last.get_future().share();
    std::atomic<bool> first_finished{false};
    std::atomic<bool> last_returning{false};
    std::vector<int> consumed;
    auto consume = [&](int v) {
      consumed.push_back(v);
      if (v == 0) {
        release_last.set_value();
        while (!last_returning.load(std::memory_order_acquire))
          std::this_thread::yield();
        // Give the worker ample time to push item 1 into completed_ and drop in_flight_ to 0
        // before DrainLocked re-acquires the mutex.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    };
    pool.Enqueue(
        [&]() {
          first_finished.store(true, std::memory_order_release);
          return 0;
        },
        consume);
    pool.Enqueue(
        [&]() {
          wait_last.wait();
          last_returning.store(true, std::memory_order_release);
          return 1;
        },
        consume);
    while (!first_finished.load(std::memory_order_acquire))
      std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    pool.DrainAll(consume);
    Require(consumed.size() == 2 && consumed[0] == 0 && consumed[1] == 1,
            "BoundedResultPool::DrainAll dropped the last completed item during consume()");
  }

  // 2) Same unlock-window race when the final worker throws an exception: must never swallow err_.
  for (int trial = 0; trial < 16; ++trial) {
    BoundedResultPool<int> pool(2, 4);
    std::promise<void> release_last;
    std::shared_future<void> wait_last = release_last.get_future().share();
    std::atomic<bool> first_finished{false};
    std::atomic<bool> last_throwing{false};
    auto consume = [&](int v) {
      if (v == 0) {
        release_last.set_value();
        while (!last_throwing.load(std::memory_order_acquire))
          std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    };
    pool.Enqueue(
        [&]() {
          first_finished.store(true, std::memory_order_release);
          return 0;
        },
        consume);
    pool.Enqueue(
        [&]() -> int {
          wait_last.wait();
          last_throwing.store(true, std::memory_order_release);
          throw std::runtime_error("last_worker_boom");
        },
        consume);
    while (!first_finished.load(std::memory_order_acquire))
      std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    bool caught = false;
    try {
      pool.DrainAll(consume);
    } catch (const std::runtime_error& e) {
      caught = (std::string(e.what()) == "last_worker_boom");
    }
    Require(caught, "BoundedResultPool::DrainAll swallowed exception from final worker");
  }

  // 3) High-concurrency stress test: every enqueued ID [0..N) must be consumed exactly once.
  {
    constexpr int kCount = 2000;
    BoundedResultPool<int> pool(16, 32);
    std::vector<int> seen(kCount, 0);
    int total = 0;
    auto consume = [&](int id) {
      Require(id >= 0 && id < kCount, "BoundedResultPool produced out-of-range id");
      ++seen[size_t(id)];
      ++total;
    };
    for (int i = 0; i < kCount; ++i) {
      pool.Enqueue(
          [i]() {
            if ((i & 31) == 0)
              std::this_thread::yield();
            return i;
          },
          consume);
    }
    pool.DrainAll(consume);
    Require(total == kCount,
            "BoundedResultPool stress count mismatch: got " + std::to_string(total));
    for (int i = 0; i < kCount; ++i)
      Require(seen[size_t(i)] == 1,
              "BoundedResultPool stress missing/duplicate id " + std::to_string(i));
  }
}

void TestDynamicLasFilterMultiEpisodeVoxelAndStaticOcclusion() {
  TempDirGuard tmp("dyn_las_v3");
  Camera cam0;
  cam0.label = "L";
  cam0.width = 256;
  cam0.height = 256;
  cam0.params = {100.0, 100.0, 128.0, 128.0, 0.0, 0.0, 0.0, 0.0};

  // Scenario 1: Foreground static pillar occlusion immunity (single-window synchronous frames).
  // Frame 0 (t=100.0) stands at (0, 0, 0) behind a static pillar at z=2.5 m (mask=255 everywhere);
  // Frame 1 (t=100.2) stands sideways at (2.0, 0, 3.0) with an unobstructed view of the dynamic
  // person at (0, 0, 7.0) (projected into dynamic mask==0). Without static_zbuf occlusion gating,
  // Frame 0's foreground pillar ray grants false static confirmation to (0, 0, 7.0)!
  {
    Scene scene;
    Reconstruction model;
    model.cameras = {cam0};
    scene.images.resize(2);
    model.images.resize(2);
    for (uint32_t i = 0; i < 2; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].week = 2447;
      scene.images[i].seconds = 100.0 + 0.2 * double(i);
      scene.images[i].name = "L/occ_" + std::to_string(i) + ".JPG";
      model.images[i].camera = 0;
      model.images[i].registered = true;
    }
    model.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());
    // Frame 1 at (2.0, 0, 3.0) looking along +Z: person at (0, 0, 7.0) has xc = (-2.0, 0, 4.0).
    model.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-2.0, 0.0, -3.0));

    auto make_valid_mask = []() {
      Image m = Image::Create(256, 256, 1, PixelType::U8, true);
      for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 256; ++x)
          if (std::hypot(x - 128.0, y - 128.0) <= 118.0)
            m.At<uint8_t>(y, x) = 255;
      return m;
    };
    WriteImage(MaskCacheFile(tmp.path, 0), make_valid_mask());
    Image m1 = make_valid_mask();
    // Project xc = (-2.0, 0, 4.0): theta = atan2(2, 4) = 0.46365 => u = 128 - 46.365 = 81.6, v = 128.
    for (int y = 104; y < 152; ++y)
      for (int x = 60; x < 104; ++x)
        m1.At<uint8_t>(y, x) = 0;
    WriteImage(MaskCacheFile(tmp.path, 1), m1);

    LasHeader h;
    h.format = 3;
    h.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
    h.origin = Eigen::Vector3d::Zero();
    auto make_pt = [&](double x, double y, double z, double t) {
      LasPoint p;
      p.raw = {int32_t(std::llround(x * 1000.0)), int32_t(std::llround(y * 1000.0)),
               int32_t(std::llround(z * 1000.0))};
      p.gps_time = t;
      return p;
    };

    std::vector<LasPoint> chunk;
    // Dense foreground static pillar at z = 2.5 m around center ray of Frame 0.
    for (int iy = -3; iy <= 3; ++iy)
      for (int ix = -3; ix <= 3; ++ix)
        chunk.push_back(make_pt(ix * 0.03, iy * 0.03, 2.50, 100.1));
    const size_t person_idx = chunk.size();
    chunk.push_back(make_pt(0.0, 0.0, 7.00, 100.1));  // Behind pillar in Frame 0, dynamic in Frame 1!

    DynamicLasFilter filter(scene, model, tmp.path, 0.0);
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, chunk, drop, 2);
    for (size_t i = 0; i < person_idx; ++i)
      Require(drop[i] == 0, "Foreground static pillar points must be preserved");
    Require(drop[person_idx] == 1,
            "Dynamic person occluded by foreground pillar in Frame 0 must still be culled by Frame 1");
  }

  // Scenario 2: Multi-episode wooden bench + seated people (Pass 1 empty bench at d=3.5 m,
  // Pass 2 & Pass 4 seated person missed by far d=14.0 m segmentation state==0, Pass 3 close
  // d=3.5 m dynamic segmentation state==1 with dilated mask overlapping the wooden bench top).
  {
    const fs::path masks2 = tmp.path / "bench_masks";
    fs::create_directories(masks2);
    Scene scene;
    Reconstruction model;
    model.cameras = {cam0};
    // 5 episodes: Pass 1 (t=100, d=3.5m empty bench), Pass 2 (t=130, d=14m far miss),
    // Pass 3 (t=160, d=3.5m close dynamic), Pass 3b (t=175, d=15m far miss between two LAS sweeps
    // with zero simultaneous LAS hits), Pass 4 (t=190, d=14m far miss).
    const std::array<double, 5> pass_t{100.0, 130.0, 160.0, 175.0, 190.0};
    const std::array<double, 5> cam_z{-3.5, -14.0, -3.5, -15.0, -14.0};
    scene.images.resize(5);
    model.images.resize(5);
    for (uint32_t i = 0; i < 5; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].week = 2447;
      scene.images[i].seconds = pass_t[i];
      scene.images[i].name = "L/pass_" + std::to_string(i) + ".JPG";
      model.images[i].camera = 0;
      model.images[i].registered = true;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.0, 0.0, -cam_z[i]));

      Image m = Image::Create(256, 256, 1, PixelType::U8, true);
      for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 256; ++x)
          if (std::hypot(x - 128.0, y - 128.0) <= 118.0)
            m.At<uint8_t>(y, x) = 255;
      if (i == 2) {
        // Only close Pass 3 (t=160, d=3.5 m) segments the seated person, and its dilated dynamic
        // mask overlaps the wooden bench at y=0 as well as the torso at y=-0.45 m!
        for (int y = 96; y < 148; ++y)
          for (int x = 104; x < 152; ++x)
            m.At<uint8_t>(y, x) = 0;
      }
      WriteImage(MaskCacheFile(masks2, i), m);
    }

    LasHeader h;
    h.format = 3;
    h.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
    h.origin = Eigen::Vector3d::Zero();

    std::vector<Vec3i> coords;
    std::vector<float> gps_rel;
    const double gps_t0 = 100.0;
    auto push_pt = [&](double x, double y, double z, double abs_t) {
      coords.push_back(Vec3i{int32_t(std::llround(x * 1000.0)), int32_t(std::llround(y * 1000.0)),
                             int32_t(std::llround(z * 1000.0))});
      gps_rel.push_back(float(abs_t - gps_t0));
    };

    // [0..24): Pass 1 empty wooden bench at y = +0.02 m, z = 0.0 m (d = 3.5 m in Pass 1) -> MUST 100% SURVIVE!
    for (int k = 0; k < 24; ++k)
      push_pt((k - 12) * 0.005, 0.02, 0.0, 100.05);
    const size_t n_bench_pass1 = coords.size();

    // [24..48): Seated person torso above bench at y = -0.45 m, z = 0.0 m scanned during Pass 2 (far miss t=130),
    //           Pass 3 (close dynamic t=160), and Pass 4 (far miss t=190) -> ALL MUST BE CULLED!
    for (int k = 0; k < 8; ++k)
      push_pt((k - 4) * 0.005, -0.45, 0.0, 130.05);  // Pass 2 far miss (14 m)
    for (int k = 0; k < 8; ++k)
      push_pt((k - 4) * 0.005, -0.45, 0.0, 160.05);  // Pass 3 close dynamic (3.5 m)
    for (int k = 0; k < 8; ++k)
      push_pt((k - 4) * 0.005, -0.45, 0.0, 190.05);  // Pass 4 far miss (14 m)
    // Posture-sway far-only points (+11 cm shift into adjacent 6 cm voxel, hit ONLY during far
    // 14 m Pass 4 miss and never seen in close Pass 1 or Pass 3) -> MUST ALSO BE CULLED!
    for (int k = 0; k < 4; ++k)
      push_pt((k - 2) * 0.005, -0.56, 0.0, 190.05);

    const fs::path c_path = tmp.path / "bench_coords.bin";
    const fs::path g_path = tmp.path / "bench_gps.bin";
    {
      std::ofstream co(c_path, std::ios::binary | std::ios::trunc);
      std::ofstream go(g_path, std::ios::binary | std::ios::trunc);
      co.write(reinterpret_cast<const char*>(coords.data()),
               std::streamsize(coords.size() * sizeof(Vec3i)));
      go.write(reinterpret_cast<const char*>(gps_rel.data()),
               std::streamsize(gps_rel.size() * sizeof(float)));
    }

    DynamicLasFilter filter(scene, model, masks2, 0.0);
    filter.PrimeFromPackedCache(h, c_path, g_path, gps_t0, coords.size(), 2);
    Require(filter.IsPrimed() && filter.Stats().synced_gps_time,
            "DynamicLasFilter::PrimeFromPackedCache must prime 3D voxel table");

    std::vector<uint8_t> drop;
    uint64_t near_c = 0, sync_c = 0;
    filter.FilterPackedPointsConst(h, coords.data(), sizeof(Vec3i), gps_t0, gps_rel.data(),
                                   coords.size(), drop, near_c, sync_c, 2);
    for (size_t i = 0; i < n_bench_pass1; ++i)
      Require(drop[i] == 0, "Pass 1 wooden bench point must suffer 0% false erosion");
    for (size_t i = n_bench_pass1; i < coords.size(); ++i)
      Require(drop[i] == 1,
              "Seated person points across Pass 2/3/4 (including 14 m far misses) must be culled");

    // Also verify >100M voxel-deduped surfel interval {min_t = Pass 2 (30 s), max_t = Pass 4 (90 s)}
    // (where both endpoints were 14 m far misses and Pass 3 was an interior timestamp!) is culled
    // on the seated torso while preserved on the wooden bench ({min_t = Pass 1 (0 s), max_t = Pass 3 (60 s)}).
    const std::vector<Vec3i> dedup_raws{
        coords[0],               // Wooden bench hit in Pass 1 and Pass 3 -> KEEP
        coords[n_bench_pass1],   // Seated torso hit in Pass 2, Pass 3, Pass 4 -> DROP
    };
    const std::vector<Vec2f> dedup_intervals{
        {0.05f, 60.05f},
        {30.05f, 90.05f},
    };
    std::vector<uint8_t> dedup_drop;
    filter.FilterRawPointsFromRelIntervals(h, dedup_raws.data(), sizeof(Vec3i), gps_t0,
                                           dedup_intervals.data(), dedup_raws.size(), dedup_drop,
                                           near_c, sync_c, 2);
    Require(dedup_drop.size() == 2 && dedup_drop[0] == 0 && dedup_drop[1] == 1,
            "Primed interval filter must preserve bench surfel and cull Pass 2..4 seated surfel");

    // Verify 3D -> 2D synchronous dynamic mask consistency (BuildDynamicOcclusionGrid):
    //   (a) Pass 1 (t=100, empty bench): 0 pixels masked.
    //   (b) Pass 2 (t=130, 14 m far miss), Pass 3b (t=175, 15 m inter-sweep far miss with
    //       time-merged Pass-1 back wall las_depth = 17.5 m behind the 15 m person!), and
    //       Pass 4 (t=190, 14 m far miss): seated torso projected pixels are masked to 255 -> 0
    //       in full_mask while wooden bench pixels at y=128 stay untouched.
    //   (c) Foreground static red pillar (las_depth = 3.5 m < 14 m seated person) shields the
    //       pillar silhouette with 0 false masking.
    Require(filter.DynamicClusterCount() == 1,
            "Expected seated torso + posture-sway voxels to form 1 unified 4D dynamic cluster");
    const Image occ_pass1 =
        filter.BuildDynamicOcclusionGrid(0, cam0, model.images[0].pose, nullptr, 1, nullptr);
    Require(occ_pass1.Empty() || CountNonZero(occ_pass1) == 0,
            "Empty-bench Pass 1 must suffer 0 pixels of 2D dynamic occlusion masking");

    Image back_wall_las = Image::Create(256, 256, 1, PixelType::F32, false);
    std::fill(back_wall_las.Data<float>(), back_wall_las.Data<float>() + 256 * 256, 17.5f);
    for (uint32_t fid : {1u, 3u, 4u}) {
      const Image occ_far = filter.BuildDynamicOcclusionGrid(
          fid, cam0, model.images[fid].pose, nullptr, 1, &back_wall_las);
      Require(!occ_far.Empty() && CountNonZero(occ_far) > 0,
              "Far-pass 2D segmentation miss (including inter-sweep frame) must be masked");
      // Torso at y = -0.45 m from cam_z = -14..-15 m projects ~3.2..3.5 px above principal point
      // (128, 125), whereas wooden bench at y = +0.02 m projects at (128, 128..129).
      const int torso_y = (fid == 3u) ? 125 : 124;
      Require(occ_far.At<uint8_t>(torso_y, 128) == 255,
              "Seated person torso projection must be marked 255 in BuildDynamicOcclusionGrid");
      Require(occ_far.At<uint8_t>(131, 128) == 0,
              "Static wooden bench below seated torso must remain 0 in BuildDynamicOcclusionGrid");
      Image full_m = Image::Create(256, 256, 1, PixelType::U8, false);
      std::fill(full_m.bytes.begin(), full_m.bytes.end(), uint8_t(255));
      const uint64_t masked_px = ApplyIndoorOutOfBoxGridToMask(occ_far, full_m);
      Require(masked_px > 0 && full_m.At<uint8_t>(torso_y, 128) == 0 &&
                  full_m.At<uint8_t>(131, 128) == 255,
              "ApplyIndoorOutOfBoxGridToMask must map active dynamic projection to 0 in .gsmk");
    }

    Image fg_pillar_las = back_wall_las;
    for (int y = 115; y <= 135; ++y)
      for (int x = 118; x <= 138; ++x)
        fg_pillar_las.At<float>(y, x) = 3.5f;  // Static red pillar in front of 14 m seated person!
    const Image occ_shielded = filter.BuildDynamicOcclusionGrid(
        4, cam0, model.images[4].pose, nullptr, 1, &fg_pillar_las);
    Require(occ_shielded.Empty() || CountNonZero(occ_shielded) == 0,
            "Foreground static pillar (3.5 m < 14 m dynamic voxel) must 100% shield 2D mask");
  }

  // Scenario 3: Walking pedestrian trail across a close static door (z = 2.8 m) + near-camera
  // giant foreground operator silhouette occluding a distant static roof eave (z = 12.0 m).
  //   (a) Pedestrian walks from x = -2.0 m (t=100) through x = 0.0 m (t=102) to x = +2.0 m (t=104)
  //       at z = 1.5 m (contiguous 12 cm step trail). At t=100 and t=104, the vacated center door
  //       around pixel (128, 128) (x = 0, z = 2.8 m, confident static state==0 with synchronous
  //       pass-through LiDAR hits on the door) must suffer 0 false dynamic occlusion pixels.
  //   (b) Static roof eave at (0.0, -2.5, 12.0) grazed by LiDAR only at t=110.05 while Frame 5
  //       (t=110.0) has a giant near-camera operator silhouette (130x130 px state==1) covering the
  //       sightline, whereas Frames 0..4 see the roof eave cleanly static: roof eave points must
  //       NOT be culled in 3D nor masked in 2D.
  {
    const fs::path masks3 = tmp.path / "walk_trail_masks";
    fs::create_directories(masks3);
    Scene scene;
    Reconstruction model;
    model.cameras = {cam0};
    const std::array<double, 6> ft{100.0, 101.0, 102.0, 103.0, 104.0, 110.0};
    const std::array<double, 5> ped_x{-2.0, -1.0, 0.0, +1.0, +2.0};
    scene.images.resize(6);
    model.images.resize(6);
    for (uint32_t i = 0; i < 6; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].week = 2447;
      scene.images[i].seconds = ft[i];
      scene.images[i].name = "L/walk_" + std::to_string(i) + ".JPG";
      model.images[i].camera = 0;
      model.images[i].registered = true;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());

      Image m = Image::Create(256, 256, 1, PixelType::U8, true);
      for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 256; ++x)
          if (std::hypot(x - 128.0, y - 128.0) <= 118.0)
            m.At<uint8_t>(y, x) = 255;
      if (i < 5) {
        // Project pedestrian at (ped_x[i], 0.0, 1.5) onto cam0 (f=100, c=128) with ~24 px half-width.
        const double r = std::abs(ped_x[i]);
        const double theta = std::atan2(r, 1.5);
        const int u_ped = int(std::lround(128.0 + (ped_x[i] >= 0.0 ? 1.0 : -1.0) * 100.0 * theta));
        for (int y = 100; y <= 156; ++y)
          for (int x = std::max(0, u_ped - 22); x <= std::min(255, u_ped + 22); ++x)
            m.At<uint8_t>(y, x) = 0;
      } else {
        // Frame 5 (t=110.0): giant near-camera operator silhouette covering [60..196, 40..176]
        // (occluding distant roof eave at (0, -2.5, 12.0) -> u=128, v=128 - 20.5 = 107.5).
        for (int y = 40; y <= 176; ++y)
          for (int x = 60; x <= 196; ++x)
            m.At<uint8_t>(y, x) = 0;
      }
      WriteImage(MaskCacheFile(masks3, i), m);
    }

    LasHeader h;
    h.format = 3;
    h.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
    h.origin = Eigen::Vector3d::Zero();
    std::vector<Vec3i> coords;
    std::vector<float> gps_rel;
    const double gps_t0 = 100.0;
    auto push_pt = [&](double x, double y, double z, double abs_t) {
      coords.push_back(Vec3i{int32_t(std::llround(x * 1000.0)), int32_t(std::llround(y * 1000.0)),
                             int32_t(std::llround(z * 1000.0))});
      gps_rel.push_back(float(abs_t - gps_t0));
    };

    // Synchronous static door behind walkway at z = 2.8 m (x in [-0.4, +0.4], y in [-0.4, +0.4])
    // scanned at t = 100.05 and t = 104.05 when center door is unoccluded.
    for (double td : {100.05, 104.05}) {
      for (int iy = -4; iy <= 4; ++iy)
        for (int ix = -4; ix <= 4; ++ix)
          push_pt(ix * 0.10, iy * 0.10, 2.80, td);
    }
    const size_t roof_start = coords.size();
    // Distant static roof eave at (0, -2.5, 12.0) grazed ONLY at t = 110.05 behind giant operator mask!
    for (int k = -3; k <= 3; ++k)
      push_pt(k * 0.04, -2.50, 12.00, 110.05);
    const size_t roof_end = coords.size();

    // Contiguous 10 cm-spaced walking trail from x = -2.0 m (t=100.0) to x = +2.0 m (t=104.0) at z = 1.5 m.
    const size_t walk_start = coords.size();
    for (int step = 0; step <= 40; ++step) {
      const double xw = -2.0 + 0.10 * double(step);
      const double tw = 100.0 + 0.10 * double(step);
      for (int iy = -1; iy <= 1; ++iy)
        push_pt(xw, iy * 0.06, 1.50, tw);
    }
    const size_t walk_end = coords.size();

    const fs::path c_path = tmp.path / "walk_coords.bin";
    const fs::path g_path = tmp.path / "walk_gps.bin";
    {
      std::ofstream co(c_path, std::ios::binary | std::ios::trunc);
      std::ofstream go(g_path, std::ios::binary | std::ios::trunc);
      co.write(reinterpret_cast<const char*>(coords.data()),
               std::streamsize(coords.size() * sizeof(Vec3i)));
      go.write(reinterpret_cast<const char*>(gps_rel.data()),
               std::streamsize(gps_rel.size() * sizeof(float)));
    }

    DynamicLasFilter filter(scene, model, masks3, 0.0);
    filter.PrimeFromPackedCache(h, c_path, g_path, gps_t0, coords.size(), 2);
    Require(filter.DynamicClusterCount() > 0,
            "Walking trail must form at least one active 4D dynamic cluster");

    std::vector<uint8_t> drop;
    uint64_t near_c = 0, sync_c = 0;
    filter.FilterPackedPointsConst(h, coords.data(), sizeof(Vec3i), gps_t0, gps_rel.data(),
                                   coords.size(), drop, near_c, sync_c, 2);
    for (size_t i = roof_start; i < roof_end; ++i) {
      Require(drop[i] == 0,
              "Distant static roof eave behind near-camera giant operator silhouette must survive");
    }
    size_t walk_dropped = 0;
    for (size_t i = walk_start; i < walk_end; ++i)
      if (drop[i] != 0)
        ++walk_dropped;
    // The 5 pedestrian snapshots at x = {-2, -1, 0, +1, +2} cover ~65% of the 4 m trail
    // (midpoints at +-0.5 m / +-1.5 m fall between the 1 Hz +/-22 px masks); verify the
    // snapshot-aligned trail points (including x=0, t=102) are culled.
    Require(walk_dropped * 2 >= (walk_end - walk_start),
            "Snapshot-covered walking trail dynamic points must be culled in 3D");
    for (int snap : {0, 10, 20, 30, 40}) {
      const size_t base = walk_start + size_t(snap) * 3;
      Require(drop[base + 1] != 0,
              "Pedestrian snapshot center point on walking trail must be culled in 3D");
    }

    Image door_las = Image::Create(256, 256, 1, PixelType::F32, false);
    std::fill(door_las.Data<float>(), door_las.Data<float>() + 256 * 256, 2.80f);
    for (uint32_t fid : {0u, 4u}) {
      const Image occ =
          filter.BuildDynamicOcclusionGrid(fid, cam0, model.images[fid].pose, nullptr, 1, &door_las);
      const bool center_masked = !occ.Empty() && occ.At<uint8_t>(128, 128) != 0;
      Require(!center_masked,
              "Vacated close-range static door (x=0, z=2.8m) must suffer 0 false walking-trail masking");
      const bool roof_masked = !occ.Empty() && occ.At<uint8_t>(108, 128) != 0;
      Require(!roof_masked,
              "Distant static roof eave must suffer 0 false 2D occlusion masking");
    }
    const Image occ_mid =
        filter.BuildDynamicOcclusionGrid(2u, cam0, model.images[2u].pose, nullptr, 1, &door_las);
    Require(!occ_mid.Empty() && occ_mid.At<uint8_t>(128, 128) != 0,
            "Active pedestrian crossing in front of center door at t=102 must mask center pixel");
  }

  // Scenario 4: Regressions for (a) single-pass close static wall grazed by 1 dynamic frame inside
  // the same >= 4 s time bin, (b) moving bus (3.2 m tall x 6.0 m wide at d = 8.0 m) interior
  // dynamic votes surviving foreground-silhouette check, and (c) unsynced GPS latching ClockChecked.
  {
    const fs::path masks4 = tmp.path / "grazed_and_bus_masks";
    fs::create_directories(masks4);
    Scene scene;
    Reconstruction model;
    model.cameras = {cam0};
    const std::array<double, 6> ft{200.0, 200.5, 201.0, 201.5, 202.0, 202.5};
    scene.images.resize(6);
    model.images.resize(6);
    for (uint32_t i = 0; i < 6; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].week = 2447;
      scene.images[i].seconds = ft[i];
      scene.images[i].name = "L/s4_" + std::to_string(i) + ".JPG";
      model.images[i].camera = 0;
      model.images[i].registered = true;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());

      Image m = Image::Create(256, 256, 1, PixelType::U8, true);
      for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 256; ++x)
          if (std::hypot(x - 128.0, y - 128.0) <= 118.0)
            m.At<uint8_t>(y, x) = 255;
      // (a) Frame 0 briefly grazes static wall at (-1.2, 0.0, 4.0) -> u ~= 128 - 29 = 99, v = 128.
      if (i == 0) {
        for (int y = 114; y <= 142; ++y)
          for (int x = 86; x <= 112; ++x)
            m.At<uint8_t>(y, x) = 0;
      }
      // (b) Moving bus at (+2.0, 0.0, 8.0) -> u ~= 128 + 24 = 152, v = 128; 3.2 m tall (~40 px +
      //     dilation -> 48 px total height, 110..146..152) x 6 m wide (~80 px).
      for (int y = 104; y <= 152; ++y)
        for (int x = 116; x <= 192; ++x)
          m.At<uint8_t>(y, x) = 0;
      WriteImage(MaskCacheFile(masks4, i), m);
    }

    LasHeader h;
    h.format = 3;
    h.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
    h.origin = Eigen::Vector3d::Zero();
    std::vector<Vec3i> coords;
    std::vector<float> gps_rel;
    const double gps_t0 = 200.0;
    auto push_pt = [&](double x, double y, double z, double abs_t) {
      coords.push_back(Vec3i{int32_t(std::llround(x * 1000.0)), int32_t(std::llround(y * 1000.0)),
                             int32_t(std::llround(z * 1000.0))});
      gps_rel.push_back(float(abs_t - gps_t0));
    };

    const size_t wall_start = coords.size();
    for (double t : ft)
      push_pt(-1.20, 0.00, 4.00, t + 0.02);
    const size_t wall_end = coords.size();

    const size_t bus_start = coords.size();
    for (int k = 0; k < 4; ++k)
      push_pt(2.00 + 0.02 * k, 0.00, 8.00, ft[size_t(k)] + 0.02);
    const size_t bus_end = coords.size();

    const fs::path c_path = tmp.path / "s4_coords.bin";
    const fs::path g_path = tmp.path / "s4_gps.bin";
    {
      std::ofstream co(c_path, std::ios::binary | std::ios::trunc);
      std::ofstream go(g_path, std::ios::binary | std::ios::trunc);
      co.write(reinterpret_cast<const char*>(coords.data()),
               std::streamsize(coords.size() * sizeof(Vec3i)));
      go.write(reinterpret_cast<const char*>(gps_rel.data()),
               std::streamsize(gps_rel.size() * sizeof(float)));
    }

    DynamicLasFilter filter(scene, model, masks4, 0.0);
    filter.PrimeFromPackedCache(h, c_path, g_path, gps_t0, coords.size(), 2);
    std::vector<uint8_t> drop;
    uint64_t near_c = 0, sync_c = 0;
    filter.FilterPackedPointsConst(h, coords.data(), sizeof(Vec3i), gps_t0, gps_rel.data(),
                                   coords.size(), drop, near_c, sync_c, 2);
    // Notice wall points observed at t = 200.5..202.5 (5 static frames vs 1 grazed frame) must
    // keep the 6 cm voxel static so the un-grazed wall observations survive.
    for (size_t i = wall_start + 1; i < wall_end; ++i) {
      Require(drop[i] == 0,
              "Single-pass close static wall grazed by 1 dynamic frame in same time bin must survive");
    }
    for (size_t i = bus_start; i < bus_end; ++i) {
      Require(drop[i] != 0,
              "Moving bus interior at d=8m must not be falsely exempted as near-camera operator");
    }

    // (c) Unsynced GPS timestamps must latch ClockChecked() after PrimeFromPackedCache returns.
    DynamicLasFilter unsynced_filter(scene, model, masks4, 0.0);
    unsynced_filter.PrimeFromPackedCache(h, c_path, g_path, 99999.0, coords.size(), 2);
    Require(unsynced_filter.ClockChecked(),
            "Unsynced PrimeFromPackedCache must latch ClockChecked() to prevent concurrent rescan");
    Require(!unsynced_filter.Stats().synced_gps_time,
            "Unsynced PrimeFromPackedCache must report synced_gps_time == false");
  }
}

void TestSupervisionLasSolidFretworkPassthroughAndBlindGlareVeto() {
  constexpr int W = 96, H = 96;
  constexpr double kFocal = 305.0;  // Matches 1024-grid fisheye focal length in 古建筑.
  Image las = Image::Create(W, H, 1, PixelType::F32, true);
  Image md = Image::Create(W, H, 1, PixelType::F32, true);
  Image inv = Image::Create(W, H, 1, PixelType::U8, true);
  Image blind = Image::Create(W, H, 1, PixelType::U8, true);

  // 1) Carved wooden fretwork (挂落) at d = 5.35 m [8..44, 8..44) with 3x3 hollow openings every
  //    6 px where smooth monocular depth bridges across at 5.35 m while LiDAR penetrates through
  //    the openings to the rear eave beam at 5.95 m (+0.60 m < old 0.15*5.35 = 0.80 m tolerance!).
  for (int y = 8; y < 44; ++y) {
    for (int x = 8; x < 44; ++x) {
      md.At<float>(y, x) = 5.35f;
      const bool in_hole = ((x - 8) % 6 >= 2 && (x - 8) % 6 <= 4 &&
                            (y - 8) % 6 >= 2 && (y - 8) % 6 <= 4);
      las.At<float>(y, x) = in_hole ? 5.95f : 5.35f;
    }
  }

  // 2) Overexposed sky/glare fretwork opening [16..21, 60..65) (5x5 hole, las == 0, rgb_blind == 255)
  //    surrounded by wooden frame [8..32, 52..76) at d = 5.35 m with smooth metric_depth = 5.35 m.
  for (int y = 8; y < 32; ++y) {
    for (int x = 52; x < 76; ++x) {
      md.At<float>(y, x) = 5.35f;
      const bool glare_hole = (y >= 17 && y <= 19 && x >= 61 && x <= 63);
      if (glare_hole) {
        las.At<float>(y, x) = 0.0f;
        blind.At<uint8_t>(y, x) = 255;
      } else {
        las.At<float>(y, x) = 5.35f;
      }
    }
  }

  // 3) Dark tunnel wall [54..88, 12..46) at d = 2.0 m with rgb_blind == 255 AND sparse 2-px LAS
  //    hits (every 3x3 window still contains foreground LAS support -> MUST bridge >= 95% Solid!).
  for (int y = 54; y < 88; ++y) {
    for (int x = 12; x < 46; ++x) {
      md.At<float>(y, x) = 2.0f;
      blind.At<uint8_t>(y, x) = 255;
      if ((x % 2 == 0) && (y % 2 == 0))
        las.At<float>(y, x) = 2.0f;
    }
  }

  // 4) Wider 4x4 carved fretwork opening [64..68, 64..68) surrounded by wooden frame [54..80, 54..80)
  //    at d = 5.35 m with rear wall at 5.95 m (within 0.25*md so rear hits enter sat_ld): Step 0's
  //    overhang guard + Step 3's center-excluded ring d_fg_las must keep the 4x4 opening 0% Solid.
  for (int y = 54; y < 80; ++y) {
    for (int x = 54; x < 80; ++x) {
      md.At<float>(y, x) = 5.35f;
      const bool wide_hole = (y >= 64 && y < 68 && x >= 64 && x < 68);
      las.At<float>(y, x) = wide_hole ? 5.95f : 5.35f;
    }
  }

  const Image solid = BuildLasSolidGrid(&las, &md, inv, kFocal, blind);

  int fretwork_hole_solid = 0;
  for (int y = 10; y < 42; ++y) {
    for (int x = 10; x < 42; ++x) {
      const bool in_hole = ((x - 8) % 6 >= 2 && (x - 8) % 6 <= 4 &&
                            (y - 8) % 6 >= 2 && (y - 8) % 6 <= 4);
      if (in_hole && solid.At<uint8_t>(y, x) != 0)
        ++fretwork_hole_solid;
    }
  }
  Require(fretwork_hole_solid == 0,
          "Carved wooden fretwork openings with +0.60 m pass-through LiDAR returns must stay 0% Solid");
  int wide_hole_solid = 0;
  for (int y = 64; y < 68; ++y) {
    for (int x = 64; x < 68; ++x) {
      if (solid.At<uint8_t>(y, x) != 0)
        ++wide_hole_solid;
    }
  }
  Require(wide_hole_solid == 0,
          "Wider 4x4 carved fretwork opening with rear wall within 0.25*md must stay 0% Solid");
  Require(solid.At<uint8_t>(18, 62) == 0,
          "Overexposed rgb_blind hole with zero 3x3 LAS support must not be bridged to Solid");

  int dark_tot = 0, dark_solid = 0;
  for (int y = 62; y < 80; ++y) {
    for (int x = 20; x < 38; ++x) {
      ++dark_tot;
      if (solid.At<uint8_t>(y, x) != 0)
        ++dark_solid;
    }
  }
  Require(dark_solid * 20 >= dark_tot * 19,
          "Dark wall with sparse 2-px LAS support must still bridge to >= 95% Solid");
}

}  // namespace geosun
