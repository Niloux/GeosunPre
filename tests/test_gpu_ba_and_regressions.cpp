#include "test_common.h"

namespace geosun {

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


void TestBatch1CropLasPngAndDeliveryRegressions() {
  TempDirGuard tmp("batch1_regressions");

  // 1) IO-P1-1: ValidDomainCrop must union registered pixels beyond static_masks bbox,
  // and CropModel must skip unregistered images whose pixels lie outside the window.
  {
    Scene scene;
    scene.cameras[0] = MakeFisheyeCamera(0);
    scene.cameras[1] = MakeFisheyeCamera(1);
    scene.cameras[0].width = scene.cameras[1].width = 400;
    scene.cameras[0].height = scene.cameras[1].height = 400;
    scene.cameras[0].params[2] = scene.cameras[1].params[2] = 200.0;
    scene.cameras[0].params[3] = scene.cameras[1].params[3] = 200.0;

    Reconstruction model;
    model.cameras = scene.cameras;
    model.images.resize(3);
    scene.images.resize(3);
    for (uint32_t i = 0; i < 3; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = (i == 1) ? 1u : 0u;
      scene.images[i].name = "img_" + std::to_string(i) + ".jpg";
      model.images[i].camera = scene.images[i].camera;
      model.images[i].pose = Pose{};
    }
    model.images[0].registered = true;
    model.images[0].pixels = {Eigen::Vector2d(40.4, 200.6), Eigen::Vector2d(220.2, 210.3)};
    model.images[0].points = {NoPoint, NoPoint};
    model.images[1].registered = true;
    model.images[1].pixels = {Eigen::Vector2d(180.0, 190.0)};
    model.images[1].points = {NoPoint};
    // Unregistered image has an extreme corner pixel outside any registered mask/feature.
    model.images[2].registered = false;
    model.images[2].pixels = {Eigen::Vector2d(2.0, 2.0)};
    model.images[2].points = {NoPoint};

    const Json static_summary = {
        {"camera_nonzero_extents", Json::array({Json::array({120, 120, 300, 300}),
                                                Json::array({120, 120, 300, 300})})}};
    const auto windows =
        ValidDomainCrop(scene, model, tmp.path, 1, 16, 1, &static_summary);
    Require(windows[0].x <= 40 && windows[0].x + windows[0].width >= 221,
            "ValidDomainCrop must expand window to include registered feature pixels");
    const Reconstruction cropped = CropModel(model, windows, nullptr);
    Require(cropped.images[0].pixels[0].x() >= 0.0 &&
                cropped.images[0].pixels[0].x() <= cropped.cameras[0].width,
            "Cropped registered pixel must remain inside camera bounds");
  }

  // 2) IO-P1-3: LAS 1.2 Format 0 (no RGB) via reach_cache must produce absent gray (127,127,127),
  // matching direct ScanLas bit-for-bit.
  {
    const fs::path las0_path = tmp.path / "no_rgb_fmt0.las";
    const Eigen::Vector3d origin(0.0, 0.0, 0.0);
    const Eigen::Vector3d scale(0.001, 0.001, 0.001);
    std::vector<LasPoint> records;
    for (int i = 0; i < 36; ++i) {
      LasPoint p{};
      p.raw = {static_cast<int32_t>(std::llround((-0.8 + 0.15 * (i % 6)) / scale.x())),
               static_cast<int32_t>(std::llround((-0.5 + 0.15 * (i / 6)) / scale.y())),
               static_cast<int32_t>(std::llround(4.0 / scale.z()))};
      p.classification = 2;
      records.push_back(p);
    }
    // Write minimal LAS 1.2 Format 0 file (20-byte point records, no RGB).
    {
      std::array<uint8_t, 227> hdr{};
      std::memcpy(hdr.data(), "LASF", 4);
      hdr[24] = 1;
      hdr[25] = 2;
      auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(hdr.data() + off, &v, 2); };
      auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(hdr.data() + off, &v, 4); };
      auto put_f64 = [&](size_t off, double v) { std::memcpy(hdr.data() + off, &v, 8); };
      put_u16(94, 227);
      put_u32(96, 227);
      hdr[104] = 0;  // Point Data Format 0 (no RGB)
      put_u16(105, 20);
      put_u32(107, static_cast<uint32_t>(records.size()));
      put_f64(131, scale.x());
      put_f64(139, scale.y());
      put_f64(147, scale.z());
      put_f64(155, origin.x());
      put_f64(163, origin.y());
      put_f64(171, origin.z());
      put_f64(179, 2.0);
      put_f64(187, -2.0);
      put_f64(195, 2.0);
      put_f64(203, -2.0);
      put_f64(211, 5.0);
      put_f64(219, 3.0);
      std::ofstream out(las0_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
      for (const auto& p : records) {
        std::array<uint8_t, 20> rec{};
        std::memcpy(rec.data(), p.raw.data(), 12);
        rec[15] = p.classification;
        out.write(reinterpret_cast<const char*>(rec.data()), rec.size());
      }
      Require(static_cast<bool>(out), "Failed writing LAS format 0 test file");
    }
    const LasHeader header = ReadLasHeader(las0_path);
    Require(header.format == 0, "Expected LAS format 0");

    Reconstruction model;
    model.cameras[0] = MakeFisheyeCamera(0);
    model.cameras[1] = MakeFisheyeCamera(1);
    ModelImage img;
    img.camera = 0;
    img.registered = true;
    img.pose = Pose{};
    model.images.push_back(std::move(img));

    const fs::path ply_direct = tmp.path / "fmt0_direct.ply";
    const fs::path ply_cached = tmp.path / "fmt0_cached.ply";
    ExportLasPly(las0_path, header, ply_direct, 0.25, &model);

    LasReachData reach;
    reach.coordinates_file = tmp.path / "fmt0_coords.cache";
    reach.source_metadata = FileMetadata(las0_path);
    reach.total_records = header.count;
    reach.has_rgb = false;
    {
      std::ofstream c_out(reach.coordinates_file, std::ios::binary | std::ios::trunc);
      for (const auto& p : records) {
        c_out.write(reinterpret_cast<const char*>(p.raw.data()), 12);
        ++reach.kept_count;
      }
    }
    const Json rep_cached = ExportLasPly(las0_path, header, ply_cached, 0.25, &model, {}, {},
                                         &reach);
    Require(rep_cached.at("rgb_encoding") == "absent_gray_127",
            "Expected absent_gray_127 encoding report");
    const uint64_t n_pts = rep_cached.at("points").get<uint64_t>();
    Require(n_pts > 0, "Expected non-empty PLY from format 0 LAS");

    auto read_all_bytes = [](const fs::path& p) {
      std::ifstream in(p, std::ios::binary);
      return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
    };
    const auto b_direct = read_all_bytes(ply_direct);
    const auto b_cached = read_all_bytes(ply_cached);
    Require(b_direct == b_cached,
            "Format 0 LAS PLY via reach_cache must match direct ScanLas byte-for-byte");
    // Verify vertex RGB bytes in PLY payload are (127, 127, 127), not (0, 0, 0).
    const std::string hdr_end = "end_header\n";
    auto it = std::search(b_cached.begin(), b_cached.end(), hdr_end.begin(), hdr_end.end());
    Require(it != b_cached.end(), "Missing end_header in PLY");
    const size_t body_off = static_cast<size_t>(it - b_cached.begin()) + hdr_end.size();
    Require(b_cached.size() == body_off + size_t(n_pts) * 27u, "Unexpected PLY byte size");
    for (uint64_t i = 0; i < n_pts; ++i) {
      const size_t off = body_off + size_t(i) * 27u;
      Require(b_cached[off + 24] == 127 && b_cached[off + 25] == 127 && b_cached[off + 26] == 127,
              "Absent RGB LAS PLY vertex must be gray (127,127,127)");
    }
  }

  // 3) IO-P1-5: PNG with tRNS chunk must strip alpha cleanly (3ch Color/Unchanged, 1ch Gray),
  // and corrupt JPEGs must throw cleanly from CropJpeg/ExportNormalizedJpeg.
  {
    Image src = Image::Create(4, 4, 3, PixelType::U8, false);
    for (int y = 0; y < 4; ++y)
      for (int x = 0; x < 4; ++x) {
        src.At<uint8_t>(y, x, 0) = 30;   // B
        src.At<uint8_t>(y, x, 1) = 120;  // G
        src.At<uint8_t>(y, x, 2) = 210;  // R
      }
    const fs::path base_png = tmp.path / "base_rgb.png";
    WriteImage(base_png, src, 1);

    std::ifstream in(base_png, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
    Require(raw.size() > 33, "Base PNG too small");
    // Insert a valid 6-byte RGB tRNS chunk right after PNG signature (8) + IHDR chunk (25).
    auto crc32_png = [](const uint8_t* data, size_t len) -> uint32_t {
      uint32_t c = 0xffffffffu;
      for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k)
          c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
      }
      return c ^ 0xffffffffu;
    };
    std::vector<uint8_t> trns_chunk = {
        0, 0, 0, 6,              // length = 6
        't', 'R', 'N', 'S',      // type
        0, 0, 0, 0, 0, 0,        // transparent RGB = (0, 0, 0)
        0, 0, 0, 0               // CRC placeholder
    };
    const uint32_t crc = crc32_png(trns_chunk.data() + 4, 10);
    trns_chunk[14] = static_cast<uint8_t>((crc >> 24) & 0xff);
    trns_chunk[15] = static_cast<uint8_t>((crc >> 16) & 0xff);
    trns_chunk[16] = static_cast<uint8_t>((crc >> 8) & 0xff);
    trns_chunk[17] = static_cast<uint8_t>(crc & 0xff);

    std::vector<uint8_t> with_trns;
    with_trns.insert(with_trns.end(), raw.begin(), raw.begin() + 33);
    with_trns.insert(with_trns.end(), trns_chunk.begin(), trns_chunk.end());
    with_trns.insert(with_trns.end(), raw.begin() + 33, raw.end());
    const fs::path trns_png = tmp.path / "rgb_with_trns.png";
    {
      std::ofstream out(trns_png, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(with_trns.data()),
                static_cast<std::streamsize>(with_trns.size()));
    }

    const Image c_bgr = ReadImage(trns_png, ImageReadMode::Color);
    const Image c_rgb = ReadImage(trns_png, ImageReadMode::ColorRgb);
    const Image c_gray = ReadImage(trns_png, ImageReadMode::Gray);
    const Image c_unch = ReadImage(trns_png, ImageReadMode::Unchanged);
    Require(c_bgr.channels == 3 && c_rgb.channels == 3 && c_gray.channels == 1 &&
                c_unch.channels == 3,
            "PNG with tRNS must strip alpha to 3ch (Color/ColorRgb/Unchanged) and 1ch (Gray)");
    Require(c_bgr.At<uint8_t>(0, 0, 0) == 30 && c_bgr.At<uint8_t>(0, 0, 1) == 120 &&
                c_bgr.At<uint8_t>(0, 0, 2) == 210,
            "PNG with tRNS Color pixel mismatch");
    Require(c_rgb.At<uint8_t>(0, 0, 0) == 210 && c_rgb.At<uint8_t>(0, 0, 1) == 120 &&
                c_rgb.At<uint8_t>(0, 0, 2) == 30,
            "PNG with tRNS ColorRgb pixel mismatch");

    // Corrupt JPEG must throw cleanly in CropJpeg and ExportNormalizedJpeg.
    const fs::path bad_jpg = tmp.path / "corrupt.jpg";
    {
      std::ofstream out(bad_jpg, std::ios::binary | std::ios::trunc);
      const uint8_t garbage[] = {0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x11, 0x22};
      out.write(reinterpret_cast<const char*>(garbage), sizeof(garbage));
    }
    bool crop_threw = false;
    try {
      CropJpeg(bad_jpg, tmp.path / "out_crop.jpg", CropWindow{0, 0, 16, 16});
    } catch (const std::runtime_error&) {
      crop_threw = true;
    }
    Require(crop_threw, "CropJpeg must throw on corrupt JPEG");

    bool norm_threw = false;
    try {
      PhotometricCorrection corr;
      corr.source_camera = MakeFisheyeCamera(0);
      ExportNormalizedJpeg(bad_jpg, tmp.path / "out_norm.jpg", std::nullopt, corr);
    } catch (const std::runtime_error&) {
      norm_threw = true;
    }
    Require(norm_threw, "ExportNormalizedJpeg must throw on corrupt JPEG");
  }

#ifdef GEOSUN_DELIVERY_MODE
  // 4) P0-1: Delivery mode Run must NOT delete a pre-existing <output>.pending directory or
  // another running process's locked work/.pending directories.
  {
    const fs::path calib = tmp.path / "calib.json";
    const fs::path imgs = tmp.path / "imgs";
    const fs::path cam_pos = tmp.path / "cam.txt";
    const fs::path pos = tmp.path / "pos.txt";
    const fs::path pos_enh = tmp.path / "enh.txt";
    const fs::path las = tmp.path / "cloud.las";
    fs::create_directories(imgs);
    WriteJson(calib, Json::object());
    for (const auto& p : {cam_pos, pos, pos_enh, las}) {
      std::ofstream out(p, std::ios::binary);
      out << "stub";
    }
    const auto make_args = [&](const fs::path& out_dir) {
      return Arguments(std::vector<std::string>{"gs_pre",
                                                "run",
                                                "--camera-calib",
                                                calib.u8string(),
                                                "--images",
                                                imgs.u8string(),
                                                "--camera-pos",
                                                cam_pos.u8string(),
                                                "--pos",
                                                pos.u8string(),
                                                "--pos-enh",
                                                pos_enh.u8string(),
                                                "--las",
                                                las.u8string(),
                                                "--output",
                                                out_dir.u8string()});
    };

    // Case A: pre-existing <output>.pending must be rejected and left intact.
    const fs::path out_a = tmp.path / "delivery_out_a";
    const fs::path pend_a = tmp.path / "delivery_out_a.pending";
    const fs::path sentinel_a = pend_a / "keep.txt";
    fs::create_directories(pend_a);
    {
      std::ofstream out(sentinel_a, std::ios::binary);
      out << "keep";
    }
    bool threw_a = false;
    try {
      Run(make_args(out_a));
    } catch (const std::runtime_error&) {
      threw_a = true;
    }
    Require(threw_a, "Delivery Run must reject pre-existing <output>.pending");
    Require(fs::is_regular_file(sentinel_a),
            "Delivery Run must preserve pre-existing <output>.pending directory");

    // Case B: concurrent process holding WorkLock on <output>.work (with only .lock present)
    // must hit WorkLock and NOT arm DeliveryScratchCleanup.
    const fs::path out_b = tmp.path / "delivery_out_b";
    const fs::path work_b = tmp.path / "delivery_out_b.work";
    fs::create_directories(work_b);
    {
      WorkLock active_lock(work_b);
      bool threw_lock = false;
      try {
        Run(make_args(out_b));
      } catch (const std::runtime_error& e) {
        threw_lock = std::string(e.what()).find("lock") != std::string::npos ||
                     std::string(e.what()).find("another") != std::string::npos ||
                     std::string(e.what()).find("Work") != std::string::npos;
      }
      Require(threw_lock, "Concurrent delivery Run must fail at WorkLock");
      Require(fs::is_directory(work_b) && fs::is_regular_file(work_b / ".lock"),
              "Concurrent delivery Run failing WorkLock must NOT delete active work directory");
    }
  }
#endif
}


void TestBatch2AlgorithmAndCudaRegressions() {
  TempDirGuard tmp("batch2_regressions");

  // 1) ALG-P1-1: Non-blind geo_invalid pixel (glass/mirror/low-confidence) must NOT bypass
  // monocular verification into depths/, and p_sky == 0.5f must not set both geo_sky and valid_px.
  {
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
    est.log_scale = std::log(2.0f);
    est.transform = {64, 0, 0, 64, 64, false};
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        est.valid.At<float>(y, x) = 1.0f;
        float* np = &est.normal.At<float>(y, x, 0);
        np[0] = 0.0f;
        np[1] = 0.0f;
        np[2] = -1.0f;
      }
    }
    // Glass patch: low monocular validity (geo_invalid) -> must reject LAS punch-through!
    for (int y = 8; y < 20; ++y)
      for (int x = 8; x < 20; ++x)
        est.valid.At<float>(y, x) = 0.1f;
    // Exact p_sky == 0.5f boundary patch -> must be geo_sky=255 AND geo_invalid=255.
    for (int y = 8; y < 14; ++y)
      for (int x = 40; x < 46; ++x)
        est.sky.At<float>(y, x) = 0.5f;

    Image las_depth = Image::Create(96, 96, 1, PixelType::F32, false);
    for (int y = 0; y < 96; ++y)
      for (int x = 0; x < 96; ++x)
        las_depth.At<float>(y, x) = 2.0f;
    // Put coherent 6.0 m punch-through LAS depth behind the glass patch.
    for (int y = 12; y < 30; ++y)
      for (int x = 12; x < 30; ++x)
        las_depth.At<float>(y, x) = 6.0f;

    const MonocularSsiResult res =
        EncodeSupervisionMaps(lens, est, allowed, &las_depth, nullptr, true);
    Require(res.verified_las_depth.At<float>(60, 60) == 2.0f,
            "Clean valid wall pixel must pass LAS verification");
    Require(res.geo_invalid.At<uint8_t>(20, 20) == 255 &&
                res.verified_las_depth.At<float>(20, 20) == 0.0f &&
                res.depth_u16.At<uint16_t>(20, 20) == 0,
            "Non-blind geo_invalid pixel must NOT pass unverified LAS punch-through depth");
    Require(res.geo_sky.At<uint8_t>(16, 64) == 255 && res.geo_invalid.At<uint8_t>(16, 64) == 255 &&
                res.verified_las_depth.At<float>(16, 64) == 0.0f,
            "Exact p_sky==0.5 pixel must be classified as sky/invalid and excluded from depth");
  }

  // 2) ALG-P1-2: >2200 px half-resolution sky guided filter must NOT bleed zero alpha from
  // sky_core_w into the inner boundary of band_w and flip pure sky (128) back to static (255).
  {
    Camera cam;
    cam.label = "L";
    cam.width = 2400;
    cam.height = 2400;
    cam.params = {700.0, 700.0, 1200.0, 1200.0, 0.0, 0.0, 0.0, 0.0};
    Scene scene;
    scene.cameras = {cam, cam};
    scene.images.resize(1);
    scene.images[0].id = 0;
    scene.images[0].camera = 0;
    scene.images[0].name = "sky_halfres.jpg";
    const fs::path img_path = tmp.path / "sky_halfres.jpg";
    Image photo = Image::Create(2400, 2400, 3, PixelType::U8, false);
    for (int y = 0; y < 2400; ++y) {
      uint8_t* row = photo.Row<uint8_t>(y);
      const bool is_sky_row = y < 1200;
      for (int x = 0; x < 2400; ++x) {
        row[3 * x + 0] = is_sky_row ? 240 : 35;  // B
        row[3 * x + 1] = is_sky_row ? 225 : 40;  // G
        row[3 * x + 2] = is_sky_row ? 210 : 35;  // R
      }
    }
    WriteImage(img_path, photo, 1);
    scene.images[0].source = img_path;

    Reconstruction model;
    model.cameras = scene.cameras;
    model.images.resize(1);
    model.images[0].camera = 0;
    model.images[0].registered = true;
    model.images[0].pose = Pose{};

    auto src_fn = [&](uint32_t) { return tmp.path / "unused_src.png"; };
    auto dst_fn = [&](uint32_t) { return tmp.path / "unused_dst.png"; };
    static_masks_internal::Context ctx{scene, model, nullptr, src_fn, dst_fn};
    ctx.full_domains[0] = Image::Create(2400, 2400, 1, PixelType::U8, false);
    std::memset(ctx.full_domains[0].bytes.data(), 255, ctx.full_domains[0].bytes.size());
    ctx.las_sky_guard.resize(1);
    ctx.skies.resize(1);
    ctx.skies[0].has_raw_sky = true;

    Image mask = Image::Create(2400, 2400, 1, PixelType::U8, false);
    for (int y = 0; y < 2400; ++y)
      std::memset(mask.Row<uint8_t>(y), y < 1200 ? 128 : 255, 2400);

    static_masks_internal::ApplyCounts counts;
    static_masks_internal::RefineOutdoorSkyBoundary(ctx, 0, mask, counts);
    size_t flipped_pure_sky = 0;
    for (int y = 100; y < 1185; ++y) {
      const uint8_t* row = mask.Row<uint8_t>(y);
      for (int x = 100; x < 2300; ++x)
        if (row[x] != 128)
          ++flipped_pure_sky;
    }
    Require(flipped_pure_sky == 0,
            "Half-res sky guided filter must not flip pure sky interior back to static (flipped=" +
                std::to_string(flipped_pure_sky) + ")");
  }

  // 3) ALG-P1-4: Persistently operator-occluded region (mask==0 on all frames, not in rig_mask)
  // must stay inside geometric lens domain so >0.30 m operator LAS points get filtered.
  {
    const fs::path masks_dir = tmp.path / "dyn_persistent_op";
    fs::create_directories(masks_dir);
    Camera cam0;
    cam0.label = "L";
    cam0.width = 256;
    cam0.height = 256;
    cam0.params = {100.0, 100.0, 128.0, 128.0, 0.0, 0.0, 0.0, 0.0};

    Scene scene;
    Reconstruction model;
    model.cameras = {cam0, cam0};
    scene.images.resize(3);
    model.images.resize(3);
    for (uint32_t i = 0; i < 3; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].week = 2447;
      scene.images[i].seconds = 100.0 + double(i);
      scene.images[i].name = "L/op_" + std::to_string(i) + ".JPG";
      model.images[i].camera = 0;
      model.images[i].registered = true;
      model.images[i].pose = Pose{};
      // Operator occupies y in [168, 200), x in [112, 144) on EVERY frame (mask==0 always),
      // while there is NO rig_mask covering that region.
      Image m = cam0.Mask(FieldOfViewDegrees);
      for (int y = 168; y < 200; ++y)
        for (int x = 112; x < 144; ++x)
          m.At<uint8_t>(y, x) = 0;
      WriteImage(MaskCacheFile(masks_dir, i), m);
    }

    DynamicLasFilter filter(scene, model, masks_dir, 0.0);
    LasHeader h;
    h.format = 3;
    h.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
    h.origin = Eigen::Vector3d::Zero();
    auto make_pt = [&](const Eigen::Vector3d& w, double t) {
      LasPoint p{};
      p.raw = {int32_t(std::llround(w.x() / h.scale.x())),
               int32_t(std::llround(w.y() / h.scale.y())),
               int32_t(std::llround(w.z() / h.scale.z()))};
      p.gps_time = t;
      return p;
    };
    // Operator torso point at (0, 0.55, 0.85): distance ~1.01m > 0.30m, projects to (128, ~185).
    // Static wall point at (0.0, 0.0, 2.0): projects to (128, 128), mask==255.
    std::vector<LasPoint> chunk = {
        make_pt({0.0, 0.55, 0.85}, 101.0),
        make_pt({0.0, 0.0, 2.0}, 101.0),
    };
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, chunk, drop);
    Require(drop.size() == 2 && drop[0] == 1 && drop[1] == 0,
            "Persistent operator-occluded region must cull >0.30m operator LAS point while keeping static wall");
  }

  // 4) ALG-P1-7: RefineTrackPoint must immediately bail on non-finite (behind-camera) initial cost.
  {
    Reconstruction model;
    model.cameras[0] = MakeFisheyeCamera(0);
    model.cameras[1] = MakeFisheyeCamera(1);
    model.images.resize(2);
    for (int i = 0; i < 2; ++i) {
      model.images[i].camera = uint32_t(i);
      model.images[i].registered = true;
      model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.5 * i, 0.0, 0.0));
      model.images[i].pixels = {Eigen::Vector2d(model.cameras[i].params[2],
                                                model.cameras[i].params[3])};
      model.images[i].points = {0};
    }
    const std::vector<Observation> track = {{0, 0}, {1, 0}};
    Eigen::Vector3d behind(0.0, 0.0, -2.0);
    RefinePoint(model, track, behind);
    Require(behind == Eigen::Vector3d(0.0, 0.0, -2.0),
            "RefinePoint must leave behind-camera point untouched instead of linearizing/jumping");
  }

  // 5) GPU-P1-1: Rolling-shutter ProjectNearest must not cull reference-time pz <= 0 points that
  // rotate into positive FOV during readout.
  {
    const int w = 128, h = 128;
    Camera cam;
    cam.label = "L";
    cam.width = w;
    cam.height = h;
    cam.params = {44.0, 44.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};

    std::vector<Vec3f> rays(size_t(w) * size_t(h));
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const Eigen::Vector3d r = cam.Ray({double(x) + 0.5, double(y) + 0.5});
        rays[size_t(y) * size_t(w) + size_t(x)] = {float(r.x()), float(r.y()), float(r.z())};
      }
    }

    // Surfel at reference-time camera coords (x=1.0, y=0.0, z=-0.05): pz < 0 at s=0!
    // With rolling shutter motion_y = -0.35 rad and axis=0 (columns), at right edge s=+0.45:
    // wy = -0.1575 rad rotates +x toward +z by ~0.157 rad -> exposed pz ≈ -0.05 + 0.157 = +0.107 > 0,
    // theta ≈ atan2(0.99, 0.107) ≈ 1.46 -> make motion_y = -0.50 so exposed pz ≈ +0.175, theta ≈ 79.9 deg < 80 deg!
    supervision_gpu::Projection proj{};
    proj.rotation[0] = 1.f;
    proj.rotation[4] = 1.f;
    proj.rotation[8] = 1.f;
    for (int k = 0; k < 8; ++k)
      proj.params[k] = float(cam.params[size_t(k)]);
    proj.scales[0] = proj.scales[1] = proj.scales[2] = 0.001f;
    proj.rolling = 1;
    proj.axis = 0;
    proj.motion[1] = -0.60f;  // readout rotation around Y
    proj.max_q2 = 100.f;
    proj.min_qz_slope = 0.f;  // cos(80 deg) - 0.30 < 0 -> clamped to 0
    proj.qz_slack = 0.01f;

    supervision_gpu::Surfel s{};
    s.raw = {1000, 0, -50};  // (1.0, 0.0, -0.05) m
    s.normal = 0u;
    s.radius = 0.0f;

    ComputeStream stream;
    DeviceBuffer d_pts(sizeof(supervision_gpu::Surfel));
    DeviceBuffer d_cams(sizeof(supervision_gpu::Projection));
    DeviceBuffer d_rays(rays.size() * sizeof(Vec3f));
    DeviceBuffer d_nearest(size_t(w) * size_t(h) * sizeof(float));
    CopyH2DAsync(d_pts.data, &s, sizeof(s), stream.Handle());
    CopyH2DAsync(d_cams.data, &proj, sizeof(proj), stream.Handle());
    CopyH2DAsync(d_rays.data, rays.data(), rays.size() * sizeof(Vec3f), stream.Handle());
    std::vector<float> init_n(size_t(w) * size_t(h), 1e30f);
    CopyH2DAsync(d_nearest.data, init_n.data(), init_n.size() * sizeof(float), stream.Handle());
    supervision_gpu::ProjectNearest(
        static_cast<const supervision_gpu::Surfel*>(d_pts.data), 1, 1,
        static_cast<const supervision_gpu::Projection*>(d_cams.data),
        static_cast<const Vec3f*>(d_rays.data), static_cast<float*>(d_nearest.data), w, h,
        stream.Handle());
    supervision_gpu::ResolveNearest(static_cast<float*>(d_nearest.data), size_t(w) * size_t(h),
                                    stream.Handle());
    std::vector<float> out_n(size_t(w) * size_t(h), 0.f);
    CopyD2HAsync(out_n.data(), d_nearest.data, out_n.size() * sizeof(float), stream.Handle());
    stream.Synchronize();
    float min_hit = 0.f;
    for (float v : out_n)
      if (v > 0.f)
        min_hit = (min_hit == 0.f) ? v : std::min(min_hit, v);
    Require(min_hit > 0.9f && min_hit < 1.1f,
            "Rolling-shutter surfel with ref pz<=0 that rotates into FOV must be projected (got " +
                std::to_string(min_hit) + ")");

    // 6) GPU-P1-2: SlabSurfels must handle empty input and negative relative coords safely.
    supervision_gpu::SurfelStats stats;
    const auto empty_res =
        supervision_gpu::SlabSurfels({}, 0, {0, 0, 0}, {0.001f, 0.001f, 0.001f}, stream.Handle(),
                                     stats);
    Require(empty_res.empty(), "SlabSurfels on empty input must return empty without CUDA error");

    std::vector<Vec3i> neg_pts;
    for (int i = 0; i < 20; ++i)
      neg_pts.push_back({-500 + i * 10, -500 + (i % 5) * 10, -500});
    const auto neg_res = supervision_gpu::SlabSurfels(
        neg_pts, neg_pts.size(), {0, 0, 0}, {0.001f, 0.001f, 0.001f}, stream.Handle(), stats);
    Require(neg_res.size() == neg_pts.size(),
            "SlabSurfels with negative relative coordinates must complete cleanly without hanging");

    // 7) GPU-P1-3: ImagePreprocessor::Normalize must reject unuploaded / invalid dims / zero std.
    ImagePreprocessor pre(stream.Handle());
    bool threw_before_upload = false;
    try {
      (void)pre.Normalize(32, 32);
    } catch (const std::exception&) {
      threw_before_upload = true;
    }
    Require(threw_before_upload, "ImagePreprocessor::Normalize before Upload must throw");

    Image rgb = Image::Create(16, 16, 3, PixelType::U8, true);
    pre.Upload(rgb);
    bool threw_bad_dev = false;
    try {
      (void)pre.Normalize(16, 16, {0.f, 0.f, 0.f}, {1.f, 0.f, 1.f});
    } catch (const std::exception&) {
      threw_bad_dev = true;
    }
    Require(threw_bad_dev, "ImagePreprocessor::Normalize with zero deviation must throw");
  }
}


void TestBatch3DeliveryCheckBundleAndInvariants() {
  TempDirGuard tmp("batch3_delivery_check");
  const fs::path bundle_dir = tmp.path / "delivery_bundle";
  fs::create_directories(bundle_dir / "sparse/0");
  fs::create_directories(bundle_dir / "images/L");
  fs::create_directories(bundle_dir / "images/R");
  fs::create_directories(bundle_dir / ".gs/c0/L");
  fs::create_directories(bundle_dir / ".gs/c0/R");
  fs::create_directories(bundle_dir / ".gs/c1/L");
  fs::create_directories(bundle_dir / ".gs/c1/R");
  fs::create_directories(bundle_dir / ".gs/c2/L");
  fs::create_directories(bundle_dir / ".gs/c2/R");

  Camera cam0 = MakeFisheyeCamera(0);
  cam0.width = 64;
  cam0.height = 64;
  cam0.params[0] = cam0.params[1] = 30.0;
  cam0.params[2] = cam0.params[3] = 32.0;
  Camera cam1 = cam0;
  cam1.label = "R";

  Scene scene;
  scene.cameras = {cam0, cam1};
  scene.images.resize(2);
  scene.images[0].id = 0;
  scene.images[0].camera = 0;
  scene.images[0].name = "L/0001.jpg";
  scene.images[1].id = 1;
  scene.images[1].camera = 1;
  scene.images[1].name = "R/0001.jpg";

  Reconstruction model;
  model.cameras = scene.cameras;
  model.images.resize(2);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose = Pose{};
  model.images[1].camera = 1;
  model.images[1].registered = true;
  model.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.2, 0.0, 0.0));
  model.points.resize(1);
  model.points[0].xyz = Eigen::Vector3d(0.1, 0.0, 3.0);
  model.points[0].color = {120, 120, 120};
  for (uint32_t i = 0; i < 2; ++i) {
    const Eigen::Vector2d px = model.cameras[i].Project(model.images[i].pose.Apply(model.points[0].xyz));
    model.images[i].pixels.push_back(px);
    model.images[i].points.push_back(0);
    model.points[0].track.push_back({i, 0});
  }
  ShutterMotion valid_motion;
  valid_motion.axis = 0;
  valid_motion.readout = {0.02, 0.02};
  valid_motion.rotation = {Eigen::Vector3d(0.01, -0.02, 0.0), Eigen::Vector3d(0.01, -0.02, 0.0)};
  valid_motion.velocity = {Eigen::Vector3d(0.5, 0.0, 0.0), Eigen::Vector3d(0.5, 0.0, 0.0)};
  model.points[0].error = ShutterPointError(model, valid_motion, model.points[0]);
  WriteColmap(bundle_dir / "sparse/0", scene, model);

  Image photo = Image::Create(64, 64, 3, PixelType::U8, false);
  std::memset(photo.bytes.data(), 128, photo.bytes.size());
  Image mask = Image::Create(64, 64, 1, PixelType::U8, false);
  std::memset(mask.bytes.data(), 255, mask.bytes.size());
  Image depth = Image::Create(64, 64, 1, PixelType::U16, true);
  Image normal = Image::Create(64, 64, 2, PixelType::U8, false);
  uint8_t fu = 0, fv = 0;
  EncodeNormalOct16(0.0f, 0.0f, -1.0f, fu, fv);
  for (int y = 0; y < 64; ++y) {
    for (int x = 0; x < 64; ++x) {
      if (y < 16)
        depth.At<uint16_t>(y, x) = 20000;
      uint8_t* n = &normal.At<uint8_t>(y, x, 0);
      n[0] = fu;
      n[1] = fv;
    }
  }
  for (const auto& e : scene.images) {
    WriteImage(bundle_dir / "images" / fs::u8path(e.name), photo);
    WriteImage(bundle_dir / ".gs/c0" / fs::u8path(e.name + kBundleMaskExt), mask, 1);
    WriteSupervisionDepthGsd(bundle_dir / ".gs/c1" / fs::u8path(e.name + kSupervisionDepthExt), depth);
    WriteSupervisionNormalGsn(bundle_dir / ".gs/c2" / fs::u8path(e.name + kSupervisionNormalExt), normal);
  }

  auto expect_throws = [](const auto& fn, const std::string& msg) {
    bool threw = false;
    try {
      fn();
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, msg);
  };

  auto make_valid_bundle = [&](bool outdoor = false) {
    SceneBundle b;
    b.flags = SceneBundle::kFlagHasMasks | SceneBundle::kFlagHasSupervision |
              SceneBundle::kFlagHasDepths | SceneBundle::kFlagHasNormals |
              SceneBundle::kFlagHasSsiDepth | SceneBundle::kFlagHasRayDistance |
              SceneBundle::kFlagHasNormalsCameraOpenCV | SceneBundle::kFlagHasMetricDepthRanges |
              SceneBundle::kFlagHasCropbox | SceneBundle::kFlagHasRollingShutter;
    if (outdoor)
      b.flags |= SceneBundle::kFlagHasSolidMaskBand;
    b.cropbox = {-5.f, -5.f, -2.f, 5.f, 5.f, 6.f};
    b.cropbox_rotation = {0.f, 0.f, 15.f};
    b.registered_images = 2;
    b.selected_images = 2;
    b.rs_cameras = {{1, 0.02}, {2, 0.02}};
    for (size_t i = 0; i < 2; ++i) {
      SceneBundle::ImageRecord rec;
      rec.name = scene.images[i].name;
      rec.camera_id = int32_t(i + 1);
      rec.image_id = uint32_t(i + 1);
      rec.depth_min_m = 1.0f;
      rec.depth_max_m = 5.0f;
      rec.rs_rotation = {0.01, -0.02, 0.0};
      rec.rs_velocity = {0.5, 0.0, 0.0};
      rec.rs_translation = {0.02 * 0.5, 0.0, 0.0};
      b.images.push_back(rec);
    }
    return b;
  };

  auto make_mask_with = [](uint8_t val) {
    Image m = Image::Create(64, 64, 1, PixelType::U8, false);
    std::memset(m.bytes.data(), 255, m.bytes.size());
    m.At<uint8_t>(0, 0) = 0;
    m.At<uint8_t>(1, 1) = val;
    return m;
  };

  const fs::path mask0 = bundle_dir / ".gs/c0/L/0001.jpg.gsmk";

  // 1) Valid indoor sidecar-less delivery bundle (kFlagHasSolidMaskBand == 0, {0, 255}) must PASS.
  {
    Image indoor_mask = make_mask_with(255);
    WriteImage(mask0, indoor_mask);
    const SceneBundle valid = make_valid_bundle(false);
    WriteSceneBundle(bundle_dir / "scene.dat", valid);
    const Json checked = CheckBundle(bundle_dir);
    Require(checked.at("passed").get<bool>() && checked.contains("supervision") &&
                checked.at("supervision").at("depth_pixels").get<uint64_t>() == 2048 &&
                checked.at("supervision").at("normal_pixels").get<uint64_t>() == 8192,
            "Delivery CheckBundle must decode .gs/c0/*.gsmk, .gs/c1, and .gs/c2 pixel counts");
  }

  // 1b) Indoor delivery bundle containing 128, 192, 64, or 96 in .gs/c0/*.gsmk must THROW.
  for (uint8_t bad_val : {uint8_t(128), uint8_t(192), uint8_t(64), uint8_t(96)}) {
    WriteImage(mask0, make_mask_with(bad_val));
    expect_throws([&]() { (void)CheckBundle(bundle_dir); },
                  "Indoor delivery CheckBundle must reject mask value " + std::to_string(bad_val));
  }
  WriteImage(mask0, mask);

  // 1c) Outdoor delivery bundle (kFlagHasSolidMaskBand != 0) allows {0, 128, 176, 192, 255},
  //     rejects {64, 96, 200}, while indoor rejects 176 as well.
  {
    WriteImage(mask0, make_mask_with(kMaskExteriorTransition));
    expect_throws([&]() { (void)CheckBundle(bundle_dir); },
                  "Indoor delivery CheckBundle must reject mask value 176");
    WriteImage(mask0, mask);

    WriteSceneBundle(bundle_dir / "scene.dat", make_valid_bundle(true));
    Image outdoor_mask = Image::Create(64, 64, 1, PixelType::U8, false);
    std::memset(outdoor_mask.bytes.data(), 255, outdoor_mask.bytes.size());
    outdoor_mask.At<uint8_t>(0, 0) = 0;
    outdoor_mask.At<uint8_t>(0, 1) = 128;
    outdoor_mask.At<uint8_t>(0, 2) = 192;
    outdoor_mask.At<uint8_t>(0, 3) = kMaskExteriorTransition;
    WriteImage(mask0, outdoor_mask);
    Require(CheckBundle(bundle_dir).at("passed").get<bool>(),
            "Outdoor delivery CheckBundle must accept {0, 128, 176, 192, 255}");
    for (uint8_t bad_val : {uint8_t(64), uint8_t(96), uint8_t(200)}) {
      WriteImage(mask0, make_mask_with(bad_val));
      expect_throws([&]() { (void)CheckBundle(bundle_dir); },
                    "Outdoor delivery CheckBundle must reject mask value " +
                        std::to_string(bad_val));
    }
    WriteImage(mask0, mask);
    WriteSceneBundle(bundle_dir / "scene.dat", make_valid_bundle(false));
  }

  // 1d) Truncated .gsmk, zero-run .gsmk, or stray .png inside .gs/c0 must THROW.
  {
    std::vector<uint8_t> good_gsmk;
    EncodeGsmk(mask, good_gsmk, mask0);
    {
      std::ofstream out(mask0, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(good_gsmk.data()),
                std::streamsize(good_gsmk.size() - 2));
    }
    expect_throws([&]() { (void)CheckBundle(bundle_dir); },
                  "Delivery CheckBundle must reject truncated .gsmk");

    {
      std::vector<uint8_t> zero_run(20, 0);
      std::memcpy(zero_run.data(), "GSMK\0\0\0\1", 8);
      const uint32_t dim = 64;
      std::memcpy(zero_run.data() + 8, &dim, 4);
      std::memcpy(zero_run.data() + 12, &dim, 4);
      const uint32_t rec = 255u;  // run_len == 0, value == 255
      std::memcpy(zero_run.data() + 16, &rec, 4);
      std::ofstream out(mask0, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(zero_run.data()), std::streamsize(zero_run.size()));
    }
    expect_throws([&]() { (void)CheckBundle(bundle_dir); },
                  "Delivery CheckBundle must reject zero-run .gsmk");
    WriteImage(mask0, mask);

    const fs::path stray_png = bundle_dir / ".gs/c0/L/stray.png";
    WriteImage(stray_png, mask, 1);
    expect_throws([&]() { (void)CheckBundle(bundle_dir); },
                  "Delivery CheckBundle must reject stray .png inside .gs/c0");
    fs::remove(stray_png);
  }

  // 1e) Dev bundle checks mask_format == "gsmk_rle_v1", exact mask_size, and semantic domain.
  {
    const fs::path dev_dir = tmp.path / "dev_bundle";
    fs::create_directories(dev_dir / "sparse/0");
    fs::create_directories(dev_dir / "images/L");
    fs::create_directories(dev_dir / "images/R");
    fs::create_directories(dev_dir / "masks/L");
    fs::create_directories(dev_dir / "masks/R");
    fs::create_directories(dev_dir / "depths/L");
    fs::create_directories(dev_dir / "depths/R");
    fs::create_directories(dev_dir / "normals/L");
    fs::create_directories(dev_dir / "normals/R");
    WriteColmap(dev_dir / "sparse/0", scene, model);
    WriteSceneBundle(dev_dir / "scene.dat", make_valid_bundle(false));
    Json manifest_images = Json::array();
    Json sup_images = Json::array();
    for (size_t i = 0; i < scene.images.size(); ++i) {
      const auto& e = scene.images[i];
      const fs::path ip = dev_dir / "images" / fs::u8path(e.name);
      const fs::path mp = dev_dir / "masks" / fs::u8path(e.name + kBundleMaskExt);
      const fs::path dp = dev_dir / "depths" / fs::u8path(e.name + kSupervisionDepthExt);
      const fs::path np = dev_dir / "normals" / fs::u8path(e.name + kSupervisionNormalExt);
      WriteImage(ip, photo);
      WriteImage(mp, make_mask_with(255));
      WriteSupervisionDepthGsd(dp, depth);
      WriteSupervisionNormalGsn(np, normal);
      manifest_images.push_back({{"image_index", e.id},
                                 {"name", e.name},
                                 {"camera", e.camera},
                                 {"image_size", fs::file_size(ip)},
                                 {"mask_size", fs::file_size(mp)}});
      sup_images.push_back({{"image_index", e.id},
                            {"name", e.name},
                            {"width", 64},
                            {"height", 64},
                            {"depth_size", fs::file_size(dp)},
                            {"normal_size", fs::file_size(np)},
                            {"depth_pixels", 1024},
                            {"normal_pixels", 4096}});
    }
    Json model_sizes = Json::object();
    for (const auto* f : {"cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"})
      model_sizes[f] = fs::file_size(dev_dir / "sparse/0" / f);
#ifdef GEOSUN_DELIVERY_MODE
    const char* sup_src = "p_ssi";
    const char* dep_src = "p_depth_v2";
    const char* nrm_src = "p_norm";
#else
    const char* sup_src = "ssnet_ssi";
    const char* dep_src = "las_verified_sparse";
    const char* nrm_src = "ssnet_normals";
#endif
    Json sup_req = {{"max_size", 1024}};
    Json sup_json = {{"request", sup_req},
                     {"source", sup_src},
                     {"depth_source", dep_src},
                     {"normal_source", nrm_src},
                     {"depth_type", "ray_distance"},
                     {"depth_format", "gsd_u16_zstd_v1"},
                     {"normal_format", "gsn_oct16_zstd_v1"},
                     {"normal_frame", "opencv_camera"},
                     {"depth_pixels", 2048},
                     {"normal_pixels", 8192},
                     {"images", sup_images}};
    Json manifest = {{"mask_format", "gsmk_rle_v1"},
                     {"request", {{"supervision", sup_req}, {"mask_format", "gsmk_rle_v1"}}},
                     {"images", manifest_images},
                     {"model_files", model_sizes},
                     {"supervision", sup_json}};
    WriteJson(dev_dir / "supervision.json", sup_json);
    WriteJson(dev_dir / "manifest.json", manifest);
    // Write a minimal rolling_shutter.json sidecar since make_valid_bundle sets rolling shutter.
    WriteJson(dev_dir / "rolling_shutter.json", Json::object());
    manifest["rolling_shutter"] = {{"file", "rolling_shutter.json"},
                                   {"size_bytes", fs::file_size(dev_dir / "rolling_shutter.json")}};
    WriteJson(dev_dir / "manifest.json", manifest);
    Require(CheckBundle(dev_dir).at("passed").get<bool>(),
            "Valid Dev bundle with mask_format gsmk_rle_v1 must pass CheckBundle");

    // Wrong mask_format must throw.
    Json bad_fmt = manifest;
    bad_fmt["mask_format"] = "png";
    WriteJson(dev_dir / "manifest.json", bad_fmt);
    expect_throws([&]() { (void)CheckBundle(dev_dir); },
                  "Dev CheckBundle must reject non-gsmk_rle_v1 mask_format");

    // Missing mask_format must throw.
    Json no_fmt = manifest;
    no_fmt.erase("mask_format");
    WriteJson(dev_dir / "manifest.json", no_fmt);
    expect_throws([&]() { (void)CheckBundle(dev_dir); },
                  "Dev CheckBundle must reject missing mask_format");

    // Wrong mask_size must throw.
    Json bad_size = manifest;
    bad_size["images"][0]["mask_size"] = bad_size["images"][0]["mask_size"].get<uint64_t>() + 4;
    WriteJson(dev_dir / "manifest.json", bad_size);
    expect_throws([&]() { (void)CheckBundle(dev_dir); },
                  "Dev CheckBundle must reject mismatched mask_size");

    // Restore valid manifest, then inject invalid indoor value 128 -> must throw.
    WriteJson(dev_dir / "manifest.json", manifest);
    const fs::path dev_mask0 = dev_dir / "masks/L/0001.jpg.gsmk";
    Image bad_dev_mask = make_mask_with(128);
    WriteImage(dev_mask0, bad_dev_mask);
    manifest["images"][0]["mask_size"] = fs::file_size(dev_mask0);
    WriteJson(dev_dir / "manifest.json", manifest);
    expect_throws([&]() { (void)CheckBundle(dev_dir); },
                  "Indoor Dev CheckBundle must reject mask value 128");
  }

  // 1f) Removed bypass flags must fail CLI validation as unknown options.
  for (const char* removed_flag : {"--no-las-supervision", "--no-static-masks", "--no-ply",
                                   "--no-crop-valid-domain"}) {
    expect_throws([&]() { (void)Arguments({"geosunpre", "run", removed_flag}); },
                  std::string("Bare removed bypass flag must be rejected: ") + removed_flag);
    bool threw_unknown = false;
    try {
      Run(Arguments({"geosunpre", "run", removed_flag, "true"}));
    } catch (const std::invalid_argument& e) {
      threw_unknown = std::string(e.what()).find("Unknown option") != std::string::npos;
    }
    Require(threw_unknown,
            std::string("Run CLI validation must reject removed bypass flag as Unknown option: ") +
                removed_flag);
#ifndef GEOSUN_DELIVERY_MODE
    bool threw_export_unknown = false;
    try {
      Export(Arguments({"geosunpre", "export", removed_flag, "true"}));
    } catch (const std::invalid_argument& e) {
      threw_export_unknown = std::string(e.what()).find("Unknown option") != std::string::npos;
    }
    Require(threw_export_unknown,
            std::string("Export CLI validation must reject removed bypass flag as Unknown option: ") +
                removed_flag);
#endif
  }

  // 2) Invalid SSI depth code (< 1311) in .gs/c1 must THROW in delivery CheckBundle.
  {
    Image bad_depth = depth;
    bad_depth.At<uint16_t>(0, 0) = 500;
    WriteSupervisionDepthGsd(bundle_dir / ".gs/c1/L/0001.jpg.gsd", bad_depth);
    bool threw = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "Delivery CheckBundle must reject invalid depth code in .gs/c1");
    WriteSupervisionDepthGsd(bundle_dir / ".gs/c1/L/0001.jpg.gsd", depth);
  }

  // 3) Corrupted normal GSN in .gs/c2 must THROW in delivery CheckBundle.
  {
    auto bad_bytes = EncodeSupervisionNormalGsn(normal);
    bad_bytes.back() ^= 0xFFu;
    std::ofstream out(bundle_dir / ".gs/c2/L/0001.jpg.gsn", std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bad_bytes.data()), std::streamsize(bad_bytes.size()));
    out.close();
    bool threw = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "Delivery CheckBundle must reject corrupted normal GSN in .gs/c2");
    WriteSupervisionNormalGsn(bundle_dir / ".gs/c2/L/0001.jpg.gsn", normal);
  }

  // 4) Inverted cropbox min >= max in scene.dat must THROW.
  {
    SceneBundle bad_crop = make_valid_bundle();
    bad_crop.cropbox[0] = 6.f;
    WriteSceneBundle(bundle_dir / "scene.dat", bad_crop);
    bool threw = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "CheckBundle must reject inverted cropbox bounds in scene.dat");
  }

  // 5) Rolling shutter rs_translation mismatch or rotation exceeding 0.25 rad must THROW.
  {
    SceneBundle bad_rs = make_valid_bundle();
    bad_rs.images[0].rs_translation[0] += 0.01;
    WriteSceneBundle(bundle_dir / "scene.dat", bad_rs);
    bool threw_t = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw_t = true;
    }
    Require(threw_t, "CheckBundle must reject rs_translation != readout_s * rs_velocity");

    SceneBundle bad_rot = make_valid_bundle();
    bad_rot.images[0].rs_rotation[0] = 0.30;
    WriteSceneBundle(bundle_dir / "scene.dat", bad_rot);
    bool threw_r = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw_r = true;
    }
    Require(threw_r, "CheckBundle must reject rs_rotation > ShutterRotationBound");
  }

  // 6) kFlagActiveLight without kFlagHasPhotometricInfo must THROW; paired flags must PASS.
  {
    SceneBundle bad_al = make_valid_bundle();
    bad_al.flags |= SceneBundle::kFlagActiveLight;
    WriteSceneBundle(bundle_dir / "scene.dat", bad_al);
    bool threw_al = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw_al = true;
    }
    Require(threw_al, "CheckBundle must reject kFlagActiveLight without kFlagHasPhotometricInfo");

    SceneBundle ok_passive = make_valid_bundle();
    ok_passive.flags |= SceneBundle::kFlagHasPhotometricInfo;
    ok_passive.images[0].residual_ev = 2.75f;
    WriteSceneBundle(bundle_dir / "scene.dat", ok_passive);
    (void)CheckBundle(bundle_dir);

    SceneBundle ok_active = make_valid_bundle();
    ok_active.flags |= SceneBundle::kFlagHasPhotometricInfo | SceneBundle::kFlagActiveLight;
    ok_active.images[0].residual_ev = -0.45f;
    WriteSceneBundle(bundle_dir / "scene.dat", ok_active);
    (void)CheckBundle(bundle_dir);

    // Finite residual_ev without kFlagHasPhotometricInfo must THROW.
    SceneBundle bad_no_photo = make_valid_bundle();
    bad_no_photo.images[0].residual_ev = 1.25f;
    WriteSceneBundle(bundle_dir / "scene.dat", bad_no_photo);
    bool threw_no_photo = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw_no_photo = true;
    }
    Require(threw_no_photo, "CheckBundle must reject finite residual_ev without kFlagHasPhotometricInfo");

    // Out-of-bounds |residual_ev| > 16.0 must THROW.
    SceneBundle bad_res_oob = make_valid_bundle();
    bad_res_oob.flags |= SceneBundle::kFlagHasPhotometricInfo;
    bad_res_oob.images[0].residual_ev = 17.5f;
    WriteSceneBundle(bundle_dir / "scene.dat", bad_res_oob);
    bool threw_oob = false;
    try {
      (void)CheckBundle(bundle_dir);
    } catch (const std::runtime_error&) {
      threw_oob = true;
    }
    Require(threw_oob, "CheckBundle must reject |residual_ev| > 16.0");
  }
}

void TestBatch4P2EdgeCasesAndRegressions() {
  TempDirGuard tmp("batch4_p2_reg");

  // 1) ARCH-P2-2: ParallelFor boundary guards + Image::Create overflow + ResizeWeights validation.
  {
    std::atomic<int> hits{0};
    ParallelFor(0, 4, 1, [&](size_t) { hits.fetch_add(1); });
    Require(hits.load() == 0, "ParallelFor(0, ...) must be a no-op");
    ParallelFor(5, 0, 2, [&](size_t) { hits.fetch_add(1); });
    Require(hits.load() == 5, "ParallelFor with workers<=0 must clamp to 1 and execute all items");
    bool threw_chunk = false;
    try {
      ParallelFor(4, 2, 0, [&](size_t) {});
    } catch (const std::invalid_argument&) {
      threw_chunk = true;
    }
    Require(threw_chunk, "ParallelFor(chunk=0) must throw invalid_argument");

    bool threw_rw = false;
    try {
      (void)ResizeWeights(0, 16);
    } catch (const std::runtime_error&) {
      threw_rw = true;
    }
    Require(threw_rw, "ResizeWeights(0, 16) must throw");
  }

  // 2) IO-P2-3: Cache version & ReadModel finite/quaternion/track-bounds validation.
  {
    FeatureSet fs_in;
    fs_in.image = 0;
    fs_in.dimension = 256;
    fs_in.pixels.assign(32, {10.f, 20.f});
    fs_in.normalized.assign(32, {0.f, 0.f});
    fs_in.scores.assign(32, 1.f);
    fs_in.descriptors.assign(32 * 256, 0.1f);
    fs_in.colors.assign(32, {100, 110, 120});
    fs_in.retrieval.fill(0.0625f);
    const fs::path fpath = tmp.path / "feat_v.bin";
    WriteFeatures(fpath, fs_in);
    const auto r0 = ReadFeatureRetrieval(fpath);
    RequireNearScalar(r0[0], 0.0625, 1e-6, "ReadFeatureRetrieval versioned header parity");
    {
      std::fstream io(fpath, std::ios::binary | std::ios::in | std::ios::out);
      io.seekp(23);
      const uint32_t bad_ver = 99;
      io.write(reinterpret_cast<const char*>(&bad_ver), sizeof(bad_ver));
    }
    bool threw_fver = false;
    try {
      (void)ReadFeatureRetrieval(fpath);
    } catch (const std::runtime_error&) {
      threw_fver = true;
    }
    Require(threw_fver, "ReadFeatureRetrieval must reject unsupported version");

    Reconstruction m;
    m.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
    m.images.resize(2);
    m.images[0].camera = 0;
    m.images[0].registered = true;
    m.images[0].pose = Pose{};
    m.images[0].pixels = {{100.0, 100.0}};
    m.images[1].camera = 1;
    m.images[1].registered = true;
    m.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-1.0, 0.0, 0.0));
    m.images[1].pixels = {{100.0, 100.0}};
    m.gauge_image = 0;
    m.scale_image = 1;
    m.gauge_baseline = 1.0;
    m.points.resize(1);
    m.points[0].xyz = {0.0, 0.0, 3.0};
    m.points[0].track = {{0, 0}, {1, 0}};
    const fs::path mpath = tmp.path / "model_v.bin";
    WriteModel(mpath, m);
    const Reconstruction back = ReadModel(mpath);
    Require(back.Registered() == 2 && back.points.size() == 1, "Versioned ReadModel roundtrip");

    // Non-unit quaternion must be rejected by ReadModel.
    m.images[0].pose.params = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const fs::path bad_q_path = tmp.path / "model_badq.bin";
    WriteModel(bad_q_path, m);
    bool threw_badq = false;
    try {
      (void)ReadModel(bad_q_path);
    } catch (const std::runtime_error&) {
      threw_badq = true;
    }
    Require(threw_badq, "ReadModel must reject degenerate zero-norm quaternion");
  }

  // 3) ALG-P2-4: Camera::Project / ProjectionJacobian must return NaN on behind-camera -Z axis.
  {
    const Camera cam = MakeFisheyeCamera(0);
    const Eigen::Vector2d behind_px = cam.Project(Eigen::Vector3d(0.0, 0.0, -2.0));
    Require(!behind_px.allFinite(), "Camera::Project(0,0,-2) must not map to principal point");
    const auto behind_j = cam.ProjectionJacobian(Eigen::Vector3d(0.0, 0.0, -2.0));
    Require(!behind_j.allFinite(), "Camera::ProjectionJacobian(0,0,-2) must not be finite");
  }

  // 4) ALG-P2-2: LasDriftWarp dense-grid tail-safe gate prevents 8 m cell-boundary discontinuities
  // both beyond 8 m and in the 4..8 m Gaussian-tail band (e.g. anchors at x=15.9 and x=16.1).
  {
    std::vector<LasDriftWarp::FrameAnchor> frames;
    for (int i = 0; i < 6; ++i) {
      LasDriftWarp::FrameAnchor a;
      a.week_sec = 100.0 + i;
      a.full_gps = 100.0 + i;
      a.nav_center = Eigen::Vector3d(15.9, 0.0, 0.0);
      a.drift = Eigen::Vector3d(0.20, 0.0, 0.0);
      frames.push_back(a);
    }
    for (int i = 0; i < 6; ++i) {
      LasDriftWarp::FrameAnchor a;
      a.week_sec = 120.0 + i;
      a.full_gps = 120.0 + i;
      a.nav_center = Eigen::Vector3d(16.1, 0.0, 0.0);
      a.drift = Eigen::Vector3d(-0.20, 0.0, 0.0);
      frames.push_back(a);
    }
    const LasDriftWarp warp = LasDriftWarp::BuildFromAnchors(frames, nullptr, nullptr, nullptr);
    const Eigen::Vector3d d_lo = warp.Displacement(Eigen::Vector3d(7.999, 0.0, 0.0), NAN);
    const Eigen::Vector3d d_hi = warp.Displacement(Eigen::Vector3d(8.001, 0.0, 0.0), NAN);
    Require((d_hi - d_lo).norm() < 0.005,
            "LasDriftWarp must be continuous across 8 m cell boundary in Gaussian-tail zone");
  }

  // 5) ALG-P2-1: DynamicLasFilter must latch unique sparse GPS clock mode on transition chunk.
  {
    const fs::path masks_dir = tmp.path / "dyn_sparse_clock";
    fs::create_directories(masks_dir);
    Camera cam0;
    cam0.label = "L";
    cam0.width = 128;
    cam0.height = 128;
    cam0.params = {50.0, 50.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0.0};
    Scene scene;
    Reconstruction model;
    model.cameras = {cam0, cam0};
    scene.images.resize(2);
    model.images.resize(2);
    for (uint32_t i = 0; i < 2; ++i) {
      scene.images[i].id = i;
      scene.images[i].camera = 0;
      scene.images[i].week = 2447;
      scene.images[i].seconds = 500.0 + double(i);
      scene.images[i].name = "L/sp_" + std::to_string(i) + ".JPG";
      model.images[i].camera = 0;
      model.images[i].registered = true;
      model.images[i].pose = Pose{};
      Image m = Image::Create(128, 128, 1, PixelType::U8, true);
      WriteImage(MaskCacheFile(masks_dir, i), m);
    }
    DynamicLasFilter filter(scene, model, masks_dir, 0.0);
    LasHeader h;
    h.format = 3;
    h.scale = {0.001, 0.001, 0.001};
    // 2000 points: 1920 warm-up lead-in points (t=10.0) + 80 overlapping points (t=500.5, 4% < 10%).
    std::vector<LasPoint> chunk(2000);
    for (size_t i = 0; i < 1920; ++i) {
      chunk[i].raw = {0, 0, 2000};
      chunk[i].gps_time = 10.0;
    }
    for (size_t i = 1920; i < 2000; ++i) {
      chunk[i].raw = {0, 0, 2000};
      chunk[i].gps_time = 500.5;
    }
    std::vector<uint8_t> drop;
    filter.FilterChunk(h, chunk, drop, 2);
    Require(filter.Stats().synced_gps_time && filter.Stats().clock_mode == "week_seconds",
            "DynamicLasFilter must latch unique sparse transition chunk (>=64 hits)");
    Require(drop[1950] == 1 && drop[10] == 0,
            "Transition chunk overlapping dynamic points must be culled immediately");
  }

  // 6) ALG-P3-1: ParseSupervisionOptions must reject boundary < 1.
  {
    const Arguments bad_args({"geosunpre", "run", "--supervision-boundary", "0"});
    bool threw = false;
    try {
      (void)ParseSupervisionOptions(bad_args);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ParseSupervisionOptions must reject --supervision-boundary 0");
  }

  // 7) GPU-P2-1: Cross-thread CUDA context propagation & TryQueryDeviceMemory.
  {
    bool thread_ok = false;
    std::string thread_err;
    std::thread worker([&]() {
      try {
        DeviceMemoryInfo info{};
        if (TryQueryDeviceMemory(info) && info.total_bytes > 0) {
          DeviceBuffer buf(1024);
          thread_ok = (buf.data != nullptr);
        }
      } catch (const std::exception& e) {
        thread_err = e.what();
      }
    });
    worker.join();
    Require(thread_ok, "Fresh worker thread must initialize CUDA device context cleanly" +
                           (thread_err.empty() ? "" : (": " + thread_err)));
  }
}

void TestGpuBaDeviceSidePcgParityAndBreakdownGuard() {
  Camera cam0;
  cam0.width = 3000;
  cam0.height = 4000;
  cam0.params = {970.0, 970.0, 1500.0, 2000.0, -0.03, 0.002, -0.001, 0.0002};
  Camera cam1 = cam0;
  cam1.params[0] = 965.0;
  cam1.params[1] = 965.0;
  cam1.params[2] = 1492.0;
  cam1.params[3] = 2010.0;

  // Build a synthetic 72-image dual-fisheye metric scene with rig, planes, fixed point,
  // and nontrivial pose/point/intrinsic perturbations (including principal point & distortion).
  constexpr uint32_t kNumImgs = 72;
  Reconstruction gt;
  gt.cameras = {cam0, cam1};
  gt.gauge_image = 0;
  gt.scale_image = 1;
  gt.gauge_baseline = 0.12;
  gt.images.resize(kNumImgs);
  std::vector<Eigen::Vector3d> nav(kNumImgs);
  for (uint32_t i = 0; i < kNumImgs; ++i) {
    gt.images[i].camera = i % 2;
    gt.images[i].registered = true;
    const double t = double(i / 2);
    nav[i] = Eigen::Vector3d(0.26 * t, 0.12 * double(i % 2) + 0.15 * std::sin(0.18 * t),
                             0.05 * std::cos(0.22 * t));
    const Eigen::Quaterniond q(
        Eigen::AngleAxisd(0.05 * std::sin(0.17 * t),
                          Eigen::Vector3d(0.25, 1.0, -0.15).normalized()));
    gt.images[i].pose.Set(q, -(q * nav[i]));
  }
  std::mt19937 rng(20261229);
  std::uniform_real_distribution<double> u_ang_x(-1.05, 1.05), u_ang_y(-1.05, 1.05),
      uz(1.8, 7.5), pix_n(-0.2, 0.2);
  for (int pi = 0; pi < 520; ++pi) {
    const double z = uz(rng);
    const uint32_t len = (pi % 9 == 0) ? 14u : 7u;
    const uint32_t start = uint32_t((pi * 2) % (kNumImgs - len + 1));
    const Eigen::Vector3d anchor = nav[start + len / 2];
    ModelPoint pt;
    pt.xyz = Eigen::Vector3d(anchor.x() + z * std::tan(u_ang_x(rng)),
                             anchor.y() + z * std::tan(u_ang_y(rng)), anchor.z() + z);
    for (uint32_t id = start; id < start + len; ++id) {
      const Eigen::Vector3d v = gt.images[id].pose.Apply(pt.xyz);
      if (v.z() <= 0.4)
        continue;
      const Eigen::Vector2d px =
          gt.cameras[gt.images[id].camera].Project(v) + Eigen::Vector2d(pix_n(rng), pix_n(rng));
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
  std::normal_distribution<double> p_rot(0.0, 0.004), p_tr(0.0, 0.015), p_pt(0.0, 0.02);
  for (uint32_t i = 0; i < kNumImgs; ++i) {
    const Eigen::Vector3d dr(p_rot(rng), p_rot(rng), p_rot(rng));
    const Eigen::Quaterniond dq(
        Eigen::AngleAxisd(dr.norm(), dr.norm() > 1e-12 ? dr.normalized() : Eigen::Vector3d::UnitX()));
    const Eigen::Quaterniond q = (dq * gt.images[i].pose.Rotation()).normalized();
    const Eigen::Vector3d c =
        gt.images[i].pose.Center() + Eigen::Vector3d(p_tr(rng), p_tr(rng), p_tr(rng));
    pert.images[i].pose.Set(q, -(q * c));
  }
  for (size_t pi = 1; pi < pert.points.size(); ++pi)
    pert.points[pi].xyz += Eigen::Vector3d(p_pt(rng), p_pt(rng), p_pt(rng));
  pert.cameras[0].params[0] += 3.5;
  pert.cameras[0].params[2] -= 1.8;
  pert.cameras[0].params[4] += 0.004;
  pert.cameras[1].params[1] -= 3.0;
  pert.cameras[1].params[3] += 1.6;
  pert.cameras[1].params[5] -= 0.002;

  OptimizationOptions opt;
  opt.workers = 0;
  opt.iterations = 80;
  opt.function_tolerance = 1e-9;
  opt.navigation = nav;
  opt.fixed_points.insert(0);
  for (uint32_t i = 0; i + 1 < kNumImgs; i += 2)
    opt.frames.push_back(
        {i, i + 1, 0.0, true, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
  if (pert.points.size() > 6) {
    opt.planes.push_back({2, gt.points[2].xyz, Eigen::Vector3d(0, 0, 1), 0.02});
    opt.planes.push_back({3, gt.points[3].xyz, Eigen::Vector3d(0, 1, 0), 0.02});
  }

  // 1. 72-image principal + fixed BA parity vs FP64 Ceres reference under GPU_ITERATIVE_SCHUR.
  for (const std::string& stage : {"fixed", "principal"}) {
    Reconstruction m_ceres = pert;
    const Json rep_ceres = OptimizeCeresReferenceForTest(m_ceres, {cam0, cam1}, stage, opt);
    Require(rep_ceres.at("converged").get<bool>(),
            "72-image Ceres reference must converge (" + stage + ")");

    Reconstruction m_gpu = pert;
    GpuBaTestHooks hooks;
    hooks.force_dense_max_cols = 0;
    const auto rep_opt = TryOptimizeGpuSchur(m_gpu, {cam0, cam1}, stage, opt, &hooks);
    Require(rep_opt.has_value(), "72-image GPU_ITERATIVE_SCHUR must run (" + stage + ")");
    const Json& rep = *rep_opt;
    Require(rep.at("solver").get<std::string>() == "GPU_ITERATIVE_SCHUR",
            "Expected GPU_ITERATIVE_SCHUR solver");
    Require(rep.at("converged").get<bool>(),
            "72-image GPU_ITERATIVE_SCHUR must converge (" + stage + ")");
    const auto& timing = rep.at("timing");
    Require(timing.contains("bcj_rho") && timing.contains("bcj_alpha") &&
                timing.contains("bcj_global_dim") && timing.contains("coarse_dim") &&
                timing.contains("coarse_ready"),
            "BA timing JSON must log bcj_rho, bcj_alpha, bcj_global_dim, coarse_dim, coarse_ready");
    Require(timing.at("coarse_dim").get<int>() > 0 && timing.at("coarse_ready").get<bool>(),
            "72-image GPU_ITERATIVE_SCHUR should activate 2-level coarse preconditioner");
    Require(std::isfinite(timing.at("bcj_rho").get<double>()) &&
                timing.at("bcj_rho").get<double>() >= 0.0,
            "bcj_rho must be finite non-negative");
    const double bcj_alpha = timing.at("bcj_alpha").get<double>();
    Require(std::isfinite(bcj_alpha) && bcj_alpha > 0.0 && bcj_alpha <= 1.0,
            "bcj_alpha must be in (0, 1]");
    Require(timing.at("bcj_global_dim").get<int>() >= 0, "bcj_global_dim must be non-negative");

    const double c_ref = rep_ceres.at("final_cost").get<double>();
    const double c_gpu = rep.at("final_cost").get<double>();
    const double c_rel = std::abs(c_gpu - c_ref) / std::max(1.0, std::abs(c_ref));
    Require(c_rel < 1e-6,
            stage + ": GPU_ITERATIVE_SCHUR final_cost rel diff=" + std::to_string(c_rel));
    double max_center_diff = 0.0;
    for (size_t i = 0; i < m_gpu.images.size(); ++i)
      max_center_diff = std::max(
          max_center_diff, (m_gpu.images[i].pose.Center() - m_ceres.images[i].pose.Center()).norm());
    Require(max_center_diff < 1e-5,
            stage + ": max camera center diff=" + std::to_string(max_center_diff));
    double max_cam_diff = 0.0;
    for (int c = 0; c < 2; ++c)
      for (int k = 0; k < 8; ++k)
        max_cam_diff = std::max(
            max_cam_diff, std::abs(m_gpu.cameras[c].params[k] - m_ceres.cameras[c].params[k]) /
                              std::max(1.0, std::abs(m_ceres.cameras[c].params[k])));
    Require(max_cam_diff < 1e-5,
            stage + ": max intrinsics rel diff=" + std::to_string(max_cam_diff));
  }

  // 2. Forced mid-stride breakdown guard (RF-5): pq <= 0, rho <= 0, rho = NaN (iter 11 & iter 1).
  {
    const GpuBaPcgBreakdownReport br =
        InspectGpuBaPcgBreakdownForTest(pert, {cam0, cam1}, "principal", opt, 1e6);
    Require(br.ok, "PCG breakdown test setup must succeed");
    Require(br.dz_ref_iter10.allFinite() && br.dz_ref_iter10.norm() > 0.0,
            "Reference iter-10 dz must be finite and non-zero");

    Require(br.pq_zero_status == GpuBaLinearStatus::NumericalFailure && br.pq_zero_iters == 11,
            "pq<=0 at iter 11 must return NumericalFailure with iterations=11");
    Require(br.dz_pq_zero.allFinite() && br.s_dz_pq_zero.allFinite(),
            "pq<=0 mid-stride must keep dz and S*dz strictly finite");
    auto fmt_sci = [](double v) {
      std::ostringstream os;
      os.setf(std::ios::scientific);
      os.precision(6);
      os << v;
      return os.str();
    };
    const double ref_norm = br.dz_ref_iter10.norm();
    const double pq_diff = (br.dz_pq_zero - br.dz_ref_iter10).norm();
    const double rho_neg_diff = (br.dz_rho_neg - br.dz_ref_iter10).norm();
    const double rho_nan_diff = (br.dz_rho_nan - br.dz_ref_iter10).norm();
    const double pq_rel = pq_diff / std::max(1.0, ref_norm);
    const double rho_neg_rel = rho_neg_diff / std::max(1.0, ref_norm);
    const double rho_nan_rel = rho_nan_diff / std::max(1.0, ref_norm);
    // Allow ~1e-8 rel margin for FP64 atomicAdd non-associativity across two 10-iter CG runs.
    Require(pq_rel <= 1e-8,
            "pq<=0 mid-stride must freeze dz at iter 10 (diff=" + fmt_sci(pq_diff) +
                ", rel=" + fmt_sci(pq_rel) + ")");
    Require(br.pq_zero_host_mode_restored,
            "cuBLAS pointer mode must be restored to HOST after pq<=0 breakdown");

    Require(br.rho_neg_status == GpuBaLinearStatus::NumericalFailure && br.rho_neg_iters == 11,
            "rho<0 at iter 11 must return NumericalFailure with iterations=11");
    Require(br.dz_rho_neg.allFinite() && rho_neg_rel <= 1e-8,
            "rho<0 mid-stride must freeze dz at iter 10 without NaN/Inf (diff=" +
                fmt_sci(rho_neg_diff) + ", rel=" + fmt_sci(rho_neg_rel) + ")");
    Require(br.rho_neg_host_mode_restored,
            "cuBLAS pointer mode must be restored to HOST after rho<0 breakdown");

    Require(br.rho_nan_status == GpuBaLinearStatus::NumericalFailure && br.rho_nan_iters == 11,
            "rho=NaN at iter 11 must return NumericalFailure with iterations=11");
    Require(br.dz_rho_nan.allFinite() && rho_nan_rel <= 1e-8,
            "rho=NaN mid-stride must freeze dz at iter 10 across residual reset (diff=" +
                fmt_sci(rho_nan_diff) + ", rel=" + fmt_sci(rho_nan_rel) + ")");
    Require(br.rho_nan_host_mode_restored,
            "cuBLAS pointer mode must be restored to HOST after rho=NaN breakdown");

    Require(br.first_iter_nan_status == GpuBaLinearStatus::NumericalFailure &&
                br.first_iter_nan_iters == 1,
            "rho=NaN at iter 1 must return NumericalFailure with iterations=1");
    Require(br.dz_first_iter_nan.allFinite() && br.dz_first_iter_nan.norm() == 0.0,
            "rho=NaN at iter 1 must leave dz strictly zero and finite");
    Require(br.first_iter_nan_host_mode_restored,
            "cuBLAS pointer mode must be restored to HOST after iter-1 rho=NaN breakdown");
  }

  // 3. Dynamic forcing sequence must converge in strictly fewer total CG iterations than
  //    exact CG (q_tol=0, r_tol=0) while reaching the same final cost (<= 1e-6 relative diff).
  {
    Reconstruction m_no_force = pert;
    GpuBaTestHooks h_no_force;
    h_no_force.force_dense_max_cols = 0;
    h_no_force.disable_dynamic_forcing = true;
    const auto rep_nf = TryOptimizeGpuSchur(m_no_force, {cam0, cam1}, "principal", opt, &h_no_force);
    Require(rep_nf.has_value() && rep_nf->at("converged").get<bool>(),
            "No-forcing GPU_ITERATIVE_SCHUR run must converge");

    Reconstruction m_force = pert;
    GpuBaTestHooks h_force;
    h_force.force_dense_max_cols = 0;
    h_force.disable_dynamic_forcing = false;
    const auto rep_f = TryOptimizeGpuSchur(m_force, {cam0, cam1}, "principal", opt, &h_force);
    Require(rep_f.has_value() && rep_f->at("converged").get<bool>(),
            "Dynamic-forcing GPU_ITERATIVE_SCHUR run must converge");

    const int cg_nf = rep_nf->at("linear_iterations").get<int>();
    const int cg_f = rep_f->at("linear_iterations").get<int>();
    Require(cg_f < cg_nf, "Dynamic forcing must use strictly fewer CG iterations (" +
                              std::to_string(cg_f) + " vs " + std::to_string(cg_nf) + ")");
    const double c_nf = rep_nf->at("final_cost").get<double>();
    const double c_f = rep_f->at("final_cost").get<double>();
    const double c_rel = std::abs(c_f - c_nf) / std::max(1.0, std::abs(c_nf));
    Require(c_rel <= 1e-6,
            "Dynamic forcing final cost diff vs exact CG (q_tol=0, r_tol=0) must be <= 1e-6, got " +
                std::to_string(c_rel));
  }

  // 4. Adaptive cluster_dim / coarse_dim selection must keep 2-level coarse space active on
  //    large 6D (4,308 images) and 12D rolling-shutter scenes, and fall back to cluster_dim=192
  //    (never regressing below baseline 192) when even 384 exceeds the VRAM-aware coarse cap.
  {
    constexpr size_t kLowVram = size_t(512) << 20;
    constexpr size_t kHighVram = size_t(4096) << 20;
    Require(ResolveGpuBaMaxCoarseDim(kLowVram) == 2048, "Low VRAM coarse cap must be 2048");
    Require(ResolveGpuBaMaxCoarseDim(kHighVram) == 3072, "High VRAM coarse cap must be 3072");

    // 2,035-image 6D: ~130 clusters at c96 -> D = 828 <= 2048 (stays at c96).
    const GpuBaCoarsePlan p_jp6d =
        SelectAdaptiveBcjCoarsePlan(kHighVram, [](int cdim) -> std::pair<int, int> {
          if (cdim == 96)
            return {130, 48};
          return {65, 48};
        });
    Require(p_jp6d.use_coarse && p_jp6d.cluster_dim == 96 && p_jp6d.coarse_dim == 828,
            "2035-image 6D plan must keep c96 with coarse_dim=828");

    // 4,308-image 6D (~390 clusters at c96 -> 2,388; ~200 at c192 -> 1,248):
    // low VRAM escalates to c192, high VRAM keeps c96 within 3,072 cap.
    auto park_6d = [](int cdim) -> std::pair<int, int> {
      if (cdim == 96)
        return {390, 48};
      if (cdim == 192)
        return {200, 48};
      return {135, 48};
    };
    const GpuBaCoarsePlan p_park_low = SelectAdaptiveBcjCoarsePlan(kLowVram, park_6d);
    Require(p_park_low.use_coarse && p_park_low.cluster_dim == 192 &&
                p_park_low.coarse_dim == 1248 && p_park_low.coarse_dim <= p_park_low.max_coarse_dim,
            "4308-image 6D under low VRAM must escalate to c192 with coarse active");
    const GpuBaCoarsePlan p_park_high = SelectAdaptiveBcjCoarsePlan(kHighVram, park_6d);
    Require(p_park_high.use_coarse && p_park_high.cluster_dim == 96 &&
                p_park_high.coarse_dim == 2388 &&
                p_park_high.coarse_dim <= p_park_high.max_coarse_dim,
            "4308-image 6D under high VRAM must stay active at c96 with cap 3072");

    // 4,308-image 12D rolling shutter (~680@96, ~340@192, ~230@288, ~175@384, g=48):
    // low VRAM escalates to c288 (1,428 <= 2,048), high VRAM escalates to c192 (2,088 <= 3,072).
    auto rs_12d = [](int cdim) -> std::pair<int, int> {
      if (cdim == 96)
        return {680, 48};
      if (cdim == 192)
        return {340, 48};
      if (cdim == 288)
        return {230, 48};
      return {175, 48};
    };
    const GpuBaCoarsePlan p_rs_low = SelectAdaptiveBcjCoarsePlan(kLowVram, rs_12d);
    Require(p_rs_low.use_coarse && p_rs_low.cluster_dim == 288 && p_rs_low.coarse_dim == 1428,
            "Large 12D shutter under low VRAM must escalate to c288 with coarse active");
    const GpuBaCoarsePlan p_rs_high = SelectAdaptiveBcjCoarsePlan(kHighVram, rs_12d);
    Require(p_rs_high.use_coarse && p_rs_high.cluster_dim == 192 && p_rs_high.coarse_dim == 2088,
            "Large 12D shutter under high VRAM must escalate to c192 with coarse active");

    // Pathological graph where even c384 exceeds cap -> 1-level fallback must use cluster_dim=192.
    const GpuBaCoarsePlan p_over =
        SelectAdaptiveBcjCoarsePlan(kHighVram, [](int) -> std::pair<int, int> {
          return {600, 48};
        });
    Require(!p_over.use_coarse && p_over.cluster_dim == 192 && p_over.coarse_dim == 0,
            "Over-cap coarse plan must fall back to 1-level BCJ cluster_dim=192");
  }
}

}  // namespace geosun
