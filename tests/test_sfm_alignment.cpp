#include "test_common.h"

namespace geosun {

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

  // Monotonic relative guard for bent-SLAM floor vs rigid improvement.
  Require(!PolishPlaneFitImproved(0.062, 0.060),
          "2 mm (3.2%) jitter on 62 mm bent-SLAM floor must not trigger extra polish rounds");
  Require(!PolishPlaneFitImproved(0.080, 0.0765),
          "3.5 mm (< 5% of 80 mm) drop on bent SLAM must not trigger extra polish rounds");
  Require(PolishPlaneFitImproved(0.062, 0.058),
          "4 mm (> max(3 mm, 5% * 62 mm)) drop must trigger polish round");
  Require(PolishPlaneFitImproved(0.025, 0.021),
          "4 mm (> 3 mm) drop on rigid scene above 2 cm must trigger polish round");
  Require(!PolishPlaneFitImproved(0.019, 0.014),
          "Plane p90 <= 2 cm must stop cleanly");

  // Multi-threaded determinism (workers = 1 vs workers = 8) on >1024 points.
  {
    Reconstruction det_model;
    det_model.cameras = scene.cameras;
    const uint32_t det_imgs = 10;
    det_model.images.resize(det_imgs);
    ShutterMotion det_motion;
    det_motion.axis = 1;
    det_motion.readout = {0.028, -0.028};
    det_motion.rotation.resize(det_imgs);
    det_motion.velocity.resize(det_imgs);
    for (uint32_t i = 0; i < det_imgs; ++i) {
      det_model.images[i].camera = i % 2;
      det_model.images[i].registered = true;
      const double x = -1.8 + 0.4 * double(i);
      det_model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-x, 0.0, 0.0));
      det_motion.rotation[i] = Eigen::Vector3d(0.002 * double(i % 3), -0.003, 0.001);
      det_motion.velocity[i] = Eigen::Vector3d(1.2, 0.1 * double(i % 2), -0.05);
    }
    constexpr int kDetPoints = 1500;
    det_model.points.reserve(kDetPoints);
    for (int p = 0; p < kDetPoints; ++p) {
      ModelPoint pt;
      const double gx = -1.5 + 0.05 * double(p % 60);
      const double gy = -0.8 + 0.06 * double((p / 60) % 25);
      const double gz = (p % 17 == 0) ? 0.05 : (3.5 + 0.2 * double(p % 5));
      pt.xyz = Eigen::Vector3d(gx, gy, gz);
      for (uint32_t v = 0; v < det_imgs; ++v) {
        const Eigen::Vector3d v_ref = det_model.images[v].pose.Apply(pt.xyz);
        if (v_ref.z() <= 0.1)
          continue;
        const auto& cam = det_model.cameras[det_model.images[v].camera];
        Eigen::Vector2d px = cam.Project(v_ref);
        for (int it = 0; it < 3; ++it) {
          const double s = det_motion.Fraction(cam, px);
          const Eigen::Vector3d v_exp =
              det_motion.Apply(v, det_model.images[v].camera, s, v_ref);
          if (v_exp.z() > 0.1)
            px = cam.Project(v_exp);
        }
        if (px.x() >= 0.0 && px.x() < cam.width && px.y() >= 0.0 && px.y() < cam.height) {
          const uint32_t feat = uint32_t(det_model.images[v].pixels.size());
          det_model.images[v].pixels.push_back(px);
          det_model.images[v].points.push_back(NoPoint);
          pt.track.push_back({v, feat});
        }
      }
      det_model.points.push_back(std::move(pt));
    }
    det_model.RebuildReferences();

    std::vector<double> shift_1, shift_8;
    const Reconstruction fin_1 = FinalizeShutterModel(det_model, det_motion, 1, shift_1);
    const Reconstruction fin_8 = FinalizeShutterModel(det_model, det_motion, 8, shift_8);
    Require(fin_1.points.size() == fin_8.points.size(),
            "FinalizeShutterModel point vector size must match across workers=1 vs 8");
    Require(shift_1.size() == shift_8.size() && !shift_1.empty(),
            "FinalizeShutterModel shift count must match across workers=1 vs 8");
    for (size_t i = 0; i < shift_1.size(); ++i)
      Require(shift_1[i] == shift_8[i],
              "FinalizeShutterModel shift values must be bit-identical across workers=1 vs 8");
    for (size_t i = 0; i < fin_1.points.size(); ++i) {
      Require(fin_1.points[i].track.size() == fin_8.points[i].track.size(),
              "FinalizeShutterModel track sizes must match across workers=1 vs 8");
      Require(fin_1.points[i].error == fin_8.points[i].error,
              "FinalizeShutterModel point errors must be bit-identical across workers=1 vs 8");
    }
    Require(Statistics(shift_1) == Statistics(shift_8),
            "FinalizeShutterModel shift statistics must be identical across workers=1 vs 8");

    // CollectPolishTracks determinism (workers = 1 vs 8).
    Reconstruction track_m1 = det_model;
    Reconstruction track_m8 = det_model;
    const auto tracks_1 = CollectPolishTracks(track_m1, det_motion, 1);
    const auto tracks_8 = CollectPolishTracks(track_m8, det_motion, 8);
    Require(tracks_1 == tracks_8 && !tracks_1.empty(),
            "CollectPolishTracks track IDs must match across workers=1 vs 8");
    for (size_t i = 0; i < track_m1.points.size(); ++i)
      Require(track_m1.points[i].error == track_m8.points[i].error,
              "CollectPolishTracks point errors must be bit-identical across workers=1 vs 8");

    // PlaneErrors determinism (workers = 1 vs 8 vs default AutoWorkers) on >1024 planes.
    std::vector<PlaneConstraint> det_planes;
    det_planes.reserve(kDetPoints);
    for (int p = 0; p < kDetPoints; ++p) {
      PlaneConstraint pc;
      pc.point = uint64_t(p);
      pc.center = det_model.points[p].xyz - Eigen::Vector3d(0.0, 0.0, 0.015 + 0.002 * (p % 7));
      pc.normal = Eigen::Vector3d::UnitZ();
      pc.sigma = 0.02;
      det_planes.push_back(pc);
    }
    const Json pe_1 = PlaneErrors(fin_1, det_planes, 1);
    const Json pe_8 = PlaneErrors(fin_1, det_planes, 8);
    const Json pe_auto = PlaneErrors(fin_1, det_planes);
    Require(pe_1 == pe_8 && pe_1 == pe_auto,
            "PlaneErrors must be bit-identical across workers=1, 8, and AutoWorkers");

    // ModelQuality determinism (workers = 1 vs 8 vs default AutoWorkers) under rolling shutter.
    Scene det_scene;
    det_scene.cameras = det_model.cameras;
    det_scene.images.resize(det_imgs);
    for (uint32_t i = 0; i < det_imgs; ++i) {
      det_scene.images[i].id = i;
      det_scene.images[i].camera = i % 2;
      det_scene.images[i].name = "det_" + std::to_string(i) + ".JPG";
    }
    const Json mq_1 = ModelQuality(fin_1, det_scene, 2.0, 4.0, &det_motion, 1);
    const Json mq_8 = ModelQuality(fin_1, det_scene, 2.0, 4.0, &det_motion, 8);
    const Json mq_auto = ModelQuality(fin_1, det_scene, 2.0, 4.0, &det_motion);
    Require(mq_1 == mq_8 && mq_1 == mq_auto,
            "ModelQuality must be bit-identical across workers=1, 8, and AutoWorkers");
  }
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
    TempDirGuard tmp_guard("seam_audit");
    const fs::path& tmp_dir = tmp_guard.path;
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

void TestShutterSelectBaTracksCoversReadoutBands() {
  Reconstruction model;
  model.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  model.images.resize(3);
  const std::array<Eigen::Vector3d, 3> centers{
      Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 0.0, 0.0),
      Eigen::Vector3d(6.0, 0.0, 0.0)};
  for (uint32_t i = 0; i < 3; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -centers[i]);
  }
  const auto& cam = model.cameras[0];
  std::set<uint64_t> candidates;

  auto add_pt = [&](const Eigen::Vector3d& xyz, const std::vector<uint32_t>& imgs,
                    double forced_y, double err) -> uint64_t {
    const uint64_t pid = model.points.size();
    ModelPoint pt;
    pt.xyz = xyz;
    pt.error = err;
    for (uint32_t im : imgs) {
      const Eigen::Vector2d proj = cam.Project(model.images[im].pose.Apply(xyz));
      const Eigen::Vector2d px(std::clamp(proj.x(), 100.0, double(cam.width - 100)), forced_y);
      const uint32_t fid = uint32_t(model.images[im].pixels.size());
      model.images[im].pixels.push_back(px);
      model.images[im].points.push_back(NoPoint);
      pt.track.push_back({im, fid});
    }
    model.points.push_back(std::move(pt));
    candidates.insert(pid);
    return pid;
  };

  // 80 3-view tracks clustered strictly in the center readout bands (y in [1350, 2250] => bands 1,2),
  // leaving readout lever-arm ends (band 0: y < 900, band 3: y >= 2700) completely uncovered.
  for (int k = 0; k < 80; ++k) {
    const double y = (k % 2 == 0) ? 1400.0 : 2200.0;
    add_pt({3.0 + 0.05 * double(k - 40), 0.0, 12.0}, {0, 1, 2}, y, 0.5);
  }
  // 25 high-parallax mid/far 2-view tracks in band 0 (y = 300) and 25 in band 3 (y = 3300).
  std::set<uint64_t> far_band_ids, near_band_ids, low_par_ids, redundant_mid_ids;
  for (int k = 0; k < 25; ++k) {
    far_band_ids.insert(add_pt({1.5 + 0.1 * double(k - 12), -6.0, 15.0}, {0, 1}, 300.0, 0.6 + 0.01 * k));
    far_band_ids.insert(add_pt({1.5 + 0.1 * double(k - 12), 6.0, 15.0}, {0, 1}, 3300.0, 0.6 + 0.01 * k));
  }
  // 10 near-field (< 1.5 m) 2-view tracks in band 0 with lower error (must lose priority to Tier 0).
  for (int k = 0; k < 10; ++k)
    near_band_ids.insert(add_pt({0.2 + 0.02 * k, -0.3, 1.0}, {0, 1}, 250.0, 0.1));
  // 20 low-parallax (< 1.5 deg, d = 300 m, B = 3 m -> 0.57 deg) 2-view tracks in band 0 (must NOT fill bands).
  for (int k = 0; k < 20; ++k)
    low_par_ids.insert(add_pt({1.5 + 0.1 * k, -10.0, 300.0}, {0, 1}, 200.0, 0.05));
  // 30 redundant 2-view tracks in already-covered center band 1 (must NOT be selected).
  for (int k = 0; k < 30; ++k)
    redundant_mid_ids.insert(add_pt({1.5 + 0.1 * k, 0.0, 10.0}, {0, 1}, 1450.0, 0.2));

  model.RebuildReferences();
  const auto sel = SelectShutterBaTracks(model, candidates, /*axis=*/1, 48, 16);

  // Count selected band coverage on image 0.
  std::array<size_t, 4> band_cnt{};
  size_t picked_far = 0, picked_near = 0, picked_low_par = 0, picked_redundant = 0;
  for (uint64_t pid : sel) {
    if (far_band_ids.count(pid))
      ++picked_far;
    if (near_band_ids.count(pid))
      ++picked_near;
    if (low_par_ids.count(pid))
      ++picked_low_par;
    if (redundant_mid_ids.count(pid))
      ++picked_redundant;
    for (const auto& o : model.points[pid].track) {
      if (o.image == 0) {
        const size_t b = size_t(std::clamp(int(std::floor(model.images[0].pixels[o.feature].y() /
                                                          double(cam.height) * 4.0)),
                                           0, 3));
        ++band_cnt[b];
      }
    }
  }
  Require(band_cnt[0] == 16 && band_cnt[3] == 16,
          "Top and bottom readout bands must each be filled to 16 tracks");
  Require(picked_far == 32, "Tier-0 far/mid parallax 2-view tracks must fill both bands");
  Require(picked_near == 0, "Near-field (<1.5 m) 2-view tracks must not pre-empt Tier-0 tracks");
  Require(picked_low_par == 0, "Low-parallax (<1.5 deg) 2-view tracks must not fill readout bands");
  Require(picked_redundant == 0, "Already-covered center band must not pull redundant 2-view tracks");
}

void TestCleanupRangeScaledSigmaAndTwoViewPlaneRetention() {
  TempDirGuard tmp("cleanup_range_sigma");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& p) -> std::array<int32_t, 3> {
    return {int32_t(std::llround(p.x() / scale.x())), int32_t(std::llround(p.y() / scale.y())),
            int32_t(std::llround(p.z() / scale.z()))};
  };

  // Build two clean planar LAS walls:
  // 1) Near wall at z = 3.0 m, x in [-3, 3], y in [-2, 2]
  // 2) Far substation structure wall at z = 25.0 m, x in [-12, 12], y in [-8, 8]
  std::vector<LasPoint> records;
  for (int ix = -60; ix <= 60; ++ix) {
    for (int iy = -40; iy <= 40; ++iy) {
      LasPoint p{};
      p.raw = to_raw({0.05 * ix, 0.05 * iy, 3.0});
      p.classification = 2;
      records.push_back(p);
    }
  }
  for (int ix = -60; ix <= 60; ++ix) {
    for (int iy = -40; iy <= 40; ++iy) {
      LasPoint p{};
      p.raw = to_raw({0.20 * ix, 0.20 * iy, 25.0});
      p.classification = 2;
      records.push_back(p);
    }
  }
  const fs::path las_path = tmp.path / "range_sigma.las";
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
      fn << "2400 " << (100.0 + double(i)) << ' ' << (pts[i].x() + 1e3) << ' '
         << (pts[i].y() + 1e3) << ' ' << (pts[i].z() + 1e3) << '\n';
      fe << "2400 " << (100.0 + double(i)) << ' ' << pts[i].x() << ' ' << pts[i].y() << ' '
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

  // 8 cameras along x in [-2.1, +2.1] at z = 0 (baseline ~4.2 m => at z = 25 m parallax ~9.6 deg,
  // FixedCameraPositionSigma ~0.075 m > 0.05 m absolute cap, but <= 0.25 m = 1% * 25 m!).
  const uint32_t n_imgs = 8;
  scene.images.resize(n_imgs);
  model.images.resize(n_imgs);
  for (uint32_t i = 0; i < n_imgs; ++i) {
    const Eigen::Vector3d c(-2.1 + 0.6 * double(i), (i % 2 == 0) ? -0.15 : 0.15, 0.0);
    scene.images[i].id = i;
    scene.images[i].camera = i % 2;
    scene.images[i].week = 2400;
    scene.images[i].seconds = 100.0 + double(i);
    scene.images[i].name = (i % 2 == 0 ? "L/r_" : "R/r_") + std::to_string(i) + ".JPG";
    scene.images[i].navigation_raw = c + Eigen::Vector3d(1e3, 1e3, 1e3);
    model.images[i].camera = i % 2;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), -c);
  }

  auto add_point = [&](const Eigen::Vector3d& xyz, const std::vector<uint32_t>& imgs,
                       int bad_obs_idx = -1, double bad_shift_px = 0.0) -> uint64_t {
    const uint64_t pid = model.points.size();
    ModelPoint pt;
    pt.xyz = xyz;
    double err_sum = 0.0;
    for (size_t k = 0; k < imgs.size(); ++k) {
      const uint32_t im = imgs[k];
      const auto& cam = model.cameras[model.images[im].camera];
      const Eigen::Vector3d v = model.images[im].pose.Apply(xyz);
      Eigen::Vector2d px = cam.Project(v);
      if (int(k) == bad_obs_idx) {
        px.x() += bad_shift_px;
        err_sum += std::abs(bad_shift_px);
      }
      const uint32_t fid = uint32_t(model.images[im].pixels.size());
      model.images[im].pixels.push_back(px);
      model.images[im].points.push_back(NoPoint);
      pt.track.push_back({im, fid});
    }
    pt.error = pt.track.empty() ? 0.0 : err_sum / double(pt.track.size());
    model.points.push_back(std::move(pt));
    return pid;
  };

  // 1) 180 clean near-wall points seen by all 8 views (guarantee >= 32 obs, >= 8 cells per image).
  for (int ix = -7; ix <= 7; ++ix)
    for (int iy = -5; iy <= 6; ++iy)
      add_point({0.38 * ix, 0.30 * iy, 3.0}, {0, 1, 2, 3, 4, 5, 6, 7});

  // 2) 100 clean far-wall (z = 25 m) 3-view points with ~7-9 deg parallax:
  //    their FixedCameraPositionSigma is ~0.07-0.14 m (would ALL be killed by old 5 cm cap,
  //    causing > 10% las_supported_track_retention failure!).
  std::vector<uint64_t> far_good_ids;
  for (int ix = -4; ix <= 5; ++ix)
    for (int iy = -4; iy <= 5; ++iy)
      far_good_ids.push_back(add_point({1.5 * ix, 1.2 * iy, 25.0}, {0, 3, 7}));

  // 3) 40 3-view near-wall points where 1 observation has a 4.5 px outlier (mean err = 1.5 <= 2.0,
  //    so all 40 enter LasPlaneConstraints). Cleanup trims the bad obs leaving a clean 2-view point.
  std::vector<uint64_t> trimmed_to_two_ids;
  for (int k = 0; k < 40; ++k) {
    const double x = -2.0 + 0.1 * double(k);
    const double y = (k % 2 == 0) ? -1.4 : 1.4;
    trimmed_to_two_ids.push_back(add_point({x, y, 3.0}, {0, 4, 7}, /*bad_obs_idx=*/2, 4.5));
  }

  // 4) 10 genuinely bad far-wall low-parallax points (cameras 0 & 1, baseline 0.6 m at z=25 m ->
  //    parallax ~1.37 deg < 1.5 deg or sigma ~0.55 m > 0.25 m -> must be pruned!).
  std::vector<uint64_t> far_bad_ids;
  for (int k = 0; k < 10; ++k)
    far_bad_ids.push_back(add_point({-5.0 + double(k), 0.0, 25.0}, {0, 1, 2}));
  // Make far_bad_ids have 2.0 px reprojection error so sigma exceeds 1% * 25m = 0.25 m even with 3 views (B=1.2m).
  for (uint64_t pid : far_bad_ids) {
    auto& pt = model.points[pid];
    for (const auto& o : pt.track)
      model.images[o.image].pixels[o.feature].x() += 1.8;
    pt.error = 1.8;
  }

  model.RebuildReferences();

  // Verify PointMaxSigmaM preserves near cap and scales linearly in far field.
  RequireNearScalar(PointMaxSigmaM(model, model.points[0], 0.05, 0.01), 0.05, 1e-12,
                    "Near-field (<5 m) PointMaxSigmaM must stay strictly at 5 cm base");
  Require(PointMaxSigmaM(model, model.points[far_good_ids[0]], 0.05, 0.01) >= 0.24,
          "Far-field (25 m) PointMaxSigmaM must scale to ~1% of range (~0.25 m)");
  // Verify far_good actually had sigma > 0.05 m (proving old fixed 5 cm cap would have killed them).
  size_t far_over_5cm = 0;
  for (uint64_t pid : far_good_ids)
    if (FixedCameraPositionSigma(model, model.points[pid]) > 0.05)
      ++far_over_5cm;
  Require(far_over_5cm >= 80, "Test fixture must exercise far LAS points with sigma > 5 cm");

  AlignmentLimits limits;
  limits.median_m = 0.10;
  limits.p90_m = 0.20;
  const auto res = CleanSparseStructure(scene, model, 4, limits);
  Require(res.accepted, "CleanSparseStructure must accept with range-scaled sigma and 2-view plane retention: " +
                            res.report.dump());

  size_t kept_far_good = 0, kept_trimmed_two = 0, kept_far_bad = 0;
  for (uint64_t pid : far_good_ids)
    if (res.candidate.points[pid].track.size() >= 3)
      ++kept_far_good;
  for (uint64_t pid : trimmed_to_two_ids)
    if (res.candidate.points[pid].track.size() == 2)
      ++kept_trimmed_two;
  for (uint64_t pid : far_bad_ids)
    if (!res.candidate.points[pid].track.empty())
      ++kept_far_bad;

  Require(kept_far_good >= 95,
          "Well-triangulated 25 m LAS-backed points must be retained, kept=" +
              std::to_string(kept_far_good));
  Require(kept_trimmed_two >= 38,
          "3-view LAS plane points with 1 bad obs must be trimmed to clean 2-view and retained, kept=" +
              std::to_string(kept_trimmed_two));
  Require(kept_far_bad == 0,
          "High-sigma far-field points (>1% range) must still be pruned, kept=" +
              std::to_string(kept_far_bad));
}

}  // namespace geosun
