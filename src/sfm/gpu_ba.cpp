#include "sfm/gpu_ba.h"
#include "../dependencies/ceres_explicit_schur_precond.hpp"
#include "core/hardware_profile.h"
#include "gpu/device.h"
#include "sfm/optimization_internal.h"
#include <ceres/crs_matrix.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace geosun {

GpuBaPackedProblem PackGpuBaProblem(const Reconstruction& m, const std::array<Camera, 2>& initial,
                                    const std::string& stage, const OptimizationOptions& opt) {
  GpuBaPackedProblem p;
  p.shutter = opt.shutter != nullptr;
  p.metric = !opt.navigation.empty();
  p.fixed_rig_and_readout = opt.fixed_rig_and_readout;
  p.stage = stage;
  p.image_obs_counts.assign(m.images.size(), 0);
  p.orig_to_dense_img.assign(m.images.size(), -1);

  p.prob_velocity_requested = p.shutter && !opt.shutter_velocities.empty();
  std::vector<uint8_t> vel_constrained(m.images.size(), 0);
  if (p.prob_velocity_requested) {
    for (const auto& vp : opt.shutter_velocities)
      if (vp.image < vel_constrained.size() && vp.sigma > 0.0 && vp.velocity_world.allFinite())
        vel_constrained[vp.image] = 1;
    for (const auto& kp : opt.kinematic_pairs)
      if (kp.a < vel_constrained.size() && kp.b < vel_constrained.size() && kp.dt_seconds >= 0.05 &&
          kp.dt_seconds <= 2.5) {
        vel_constrained[kp.a] = 1;
        vel_constrained[kp.b] = 1;
      }
  }

  std::vector<uint64_t> candidate_points;
  const std::vector<uint64_t>* active_points = nullptr;
  if (!opt.selected_points.empty()) {
    candidate_points.reserve(opt.selected_points.size());
    for (const uint64_t pid : opt.selected_points)
      if (pid < m.points.size())
        candidate_points.push_back(pid);
    active_points = &candidate_points;
  } else if (!opt.variable_images.empty()) {
    bool refs_ready = true;
    for (const uint32_t id : opt.variable_images) {
      if (id >= m.images.size() || m.images[id].points.size() != m.images[id].pixels.size()) {
        refs_ready = false;
        break;
      }
    }
    if (refs_ready) {
      for (const uint32_t id : opt.variable_images)
        for (const uint64_t pid : m.images[id].points)
          if (pid != NoPoint && pid < m.points.size())
            candidate_points.push_back(pid);
      std::sort(candidate_points.begin(), candidate_points.end());
      candidate_points.erase(std::unique(candidate_points.begin(), candidate_points.end()),
                             candidate_points.end());
      active_points = &candidate_points;
    }
  }

  // Group valid planes by point id (handles 0, 1, or N planes per point).
  std::vector<uint8_t> has_plane(m.points.size(), 0);
  std::unordered_map<uint64_t, std::vector<GpuBaPlane>> planes_by_point;
  planes_by_point.reserve(opt.planes.size());
  for (const auto& pl : opt.planes) {
    if (pl.point < m.points.size() && pl.sigma > 0.0) {
      has_plane[pl.point] = 1;
      const double scale = PlaneBaseSigma / pl.sigma;
      const Eigen::Vector3d unit = pl.normal / PlaneBaseSigma;
      planes_by_point[pl.point].push_back(
          {unit.x(), unit.y(), unit.z(), pl.center.x(), pl.center.y(), pl.center.z(),
           scale * scale});
    }
  }

  struct RawTrack {
    uint64_t pid = 0;
    uint8_t is_fixed = 0;
    uint8_t bucket = 0;
    std::vector<GpuBaObs> obs;
  };
  std::vector<RawTrack> raw_tracks;
  raw_tracks.reserve(active_points ? active_points->size() : m.points.size());

  auto process_point = [&](uint64_t pid) {
    if (pid >= m.points.size())
      return;
    const auto& pt = m.points[pid];
    if (pt.track.size() < 2)
      return;
    if (!opt.variable_images.empty() &&
        std::none_of(pt.track.begin(), pt.track.end(),
                     [&](const auto& o) { return opt.variable_images.count(o.image) != 0; }))
      return;
    const bool point_fixed = opt.fixed_points.count(pid) != 0;
    RawTrack rt;
    rt.pid = pid;
    rt.is_fixed = point_fixed ? 1 : 0;
    rt.obs.reserve(pt.track.size());
    for (const auto& o : pt.track) {
      ++p.observations;
      ++p.image_obs_counts[o.image];
      const auto& image = m.images[o.image];
      const Eigen::Vector3d p_cam = image.pose.Apply(pt.xyz);
      const double depth = p_cam.z();
      if (depth <= 1e-6)
        throw std::runtime_error("BA requires initial depth > 1e-6 (point " + std::to_string(pid) +
                                 ", image " + std::to_string(o.image) + ")");
      const bool need_depth_guard =
          !point_fixed && (!p.metric || (pt.track.size() == 2 && depth < 1.0) || has_plane[pid]);
      const Eigen::Vector2d pixel = image.pixels[o.feature];
      double s_val = 0.0;
      if (p.shutter) {
        s_val = opt.shutter->Fraction(m.cameras[image.camera], pixel);
        const double exposed_depth = opt.shutter->Apply(o.image, image.camera, s_val, p_cam).z();
        if (exposed_depth <= 1e-6)
          throw std::runtime_error("Shutter BA requires initial exposed depth > 1e-6 (point " +
                                   std::to_string(pid) + ", image " + std::to_string(o.image) +
                                   ")");
      }
      GpuBaObs go;
      go.img_idx = int(o.image);  // remapped to dense index after used_images finalized
      go.px = pixel.x();
      go.py = pixel.y();
      go.s = s_val;
      if (need_depth_guard) {
        go.depth_min = 0.05 * depth;
        go.depth_gain = 1000.0 / depth;
      }
      rt.obs.push_back(go);
      p.used_images.insert(o.image);
      p.used_cameras.insert(image.camera);
    }
    if (!point_fixed)
      p.has_variable_points = true;
    const size_t k = rt.obs.size();
    rt.bucket = (k <= 8) ? 0 : ((k <= 32) ? 1 : 2);
    raw_tracks.push_back(std::move(rt));
  };

  if (active_points) {
    for (const uint64_t pid : *active_points)
      process_point(pid);
  } else {
    for (uint64_t pid = 0; pid < m.points.size(); ++pid)
      process_point(pid);
  }

  if (p.fixed_rig_and_readout && !opt.frames.empty()) {
    for (const auto& f : opt.frames) {
      if (!m.images[f.left].registered || !m.images[f.right].registered)
        continue;
      if (opt.variable_images.count(f.left) || opt.variable_images.count(f.right)) {
        p.used_images.insert(f.left);
        p.used_images.insert(f.right);
        p.used_cameras.insert(m.images[f.left].camera);
        p.used_cameras.insert(m.images[f.right].camera);
      }
    }
  }
  if (p.prob_velocity_requested && !opt.variable_images.empty()) {
    for (const auto& kp : opt.kinematic_pairs) {
      if (kp.a >= m.images.size() || kp.b >= m.images.size() || kp.dt_seconds < 0.05 ||
          kp.dt_seconds > 2.5)
        continue;
      if (!m.images[kp.a].registered || !m.images[kp.b].registered)
        continue;
      if (opt.variable_images.count(kp.a) || opt.variable_images.count(kp.b)) {
        p.used_images.insert(kp.a);
        p.used_images.insert(kp.b);
        p.used_cameras.insert(m.images[kp.a].camera);
        p.used_cameras.insert(m.images[kp.b].camera);
      }
    }
  }
  if (p.used_images.size() < 2)
    throw std::runtime_error("Insufficient BA observations");

  // Build dense image descriptors, ambient initial params, box bounds, and F-blocks.
  const int img_stride = p.shutter ? 13 : 7;
  const double inf = std::numeric_limits<double>::infinity();
  p.images.reserve(p.used_images.size());
  p.init_img_params.resize(p.used_images.size() * size_t(img_stride), 0.0);
  p.img_lb.assign(p.used_images.size() * size_t(img_stride), -inf);
  p.img_ub.assign(p.used_images.size() * size_t(img_stride), inf);

  int f_pos = 0;
  for (const uint32_t id : p.used_images) {
    const int dense_idx = int(p.images.size());
    p.orig_to_dense_img[id] = dense_idx;

    const bool fixed_pose = (!p.metric && id == m.gauge_image) ||
                            (!opt.variable_images.empty() && !opt.variable_images.count(id));
    GpuBaImageDesc desc;
    desc.orig_image_id = id;
    desc.cam_id = uint8_t(m.images[id].camera);

    double* dst = p.init_img_params.data() + size_t(dense_idx) * size_t(img_stride);
    double* lb = p.img_lb.data() + size_t(dense_idx) * size_t(img_stride);
    double* ub = p.img_ub.data() + size_t(dense_idx) * size_t(img_stride);
    std::copy_n(m.images[id].pose.params.data(), 7, dst);

    if (p.shutter) {
      std::copy_n(opt.shutter->rotation[id].data(), 3, dst + 7);
      const Eigen::Vector3d v0 = opt.shutter->velocity[id].allFinite() ? opt.shutter->velocity[id]
                                                                       : Eigen::Vector3d::Zero();
      std::copy_n(v0.data(), 3, dst + 10);
      const bool v_var = p.prob_velocity_requested && vel_constrained[id] != 0 &&
                         !(fixed_pose && p.fixed_rig_and_readout);
      if (fixed_pose && p.fixed_rig_and_readout) {
        desc.tangent_dim = 0;
      } else if (fixed_pose) {
        desc.pose_var = 0;
        desc.w_var = 1;
        desc.v_var = v_var ? 1 : 0;
        desc.tangent_dim = v_var ? 6 : 3;
        if (v_var)
          ++p.variable_velocity_count;
      } else {
        desc.pose_var = 1;
        desc.w_var = 1;
        desc.v_var = v_var ? 1 : 0;
        desc.tangent_dim = v_var ? 12 : 9;
        if (v_var)
          ++p.variable_velocity_count;
        ++p.variable_image_count;
      }
      if (!(fixed_pose && p.fixed_rig_and_readout)) {
        for (int k = 7; k < 10; ++k) {
          lb[k] = -ShutterRotationBound;
          ub[k] = ShutterRotationBound;
        }
        p.is_constrained = true;
        if (v_var) {
          for (int k = 10; k < 13; ++k) {
            lb[k] = -20.0;
            ub[k] = 20.0;
          }
        }
      }
    } else {
      if (fixed_pose) {
        desc.tangent_dim = 0;
      } else {
        desc.pose_var = 1;
        desc.tangent_dim = 6;
        ++p.variable_image_count;
      }
    }

    if (desc.tangent_dim > 0) {
      desc.f_blk = int(p.f_blocks.size());
      desc.tangent_pos = f_pos;
      p.f_blocks.push_back({GpuBaFBlockInfo::Image, dense_idx, f_pos, desc.tangent_dim});
      f_pos += desc.tangent_dim;
    }
    p.images.push_back(desc);
  }

  // Cameras (0, 1).
  const int cam_stride = p.shutter ? 9 : 8;
  p.cam_lb.fill(-inf);
  p.cam_ub.fill(inf);
  for (uint32_t cid = 0; cid < 2; ++cid) {
    double* dst = p.init_cam_params.data() + size_t(cid) * size_t(cam_stride);
    std::copy_n(m.cameras[cid].params.data(), 8, dst);
    if (p.shutter)
      dst[8] = opt.shutter->readout[cid];
  }
  for (const uint32_t cid : p.used_cameras) {
    auto& cd = p.cameras[cid];
    double* lb = p.cam_lb.data() + size_t(cid) * size_t(cam_stride);
    double* ub = p.cam_ub.data() + size_t(cid) * size_t(cam_stride);
    std::array<bool, 9> active{};
    if (p.fixed_rig_and_readout) {
      // all false
    } else if (stage == "fixed") {
      if (p.shutter)
        active[8] = true;
    } else {
      if (stage == "focal") {
        active[0] = active[1] = active[4] = active[5] = true;
      } else if (stage == "radial") {
        active[0] = active[1] = active[4] = active[5] = active[6] = active[7] = true;
      } else if (stage == "principal") {
        for (int k = 0; k < 8; ++k)
          active[k] = true;
      } else {
        throw std::runtime_error("Unknown calibration stage: " + stage);
      }
      if (p.shutter)
        active[8] = true;
      const auto delta = initial[cid].CalibrationBounds();
      for (int k = 0; k < 8; ++k) {
        lb[k] = initial[cid].params[k] - delta[k];
        ub[k] = initial[cid].params[k] + delta[k];
      }
      p.is_constrained = true;
    }
    if (p.shutter && !p.fixed_rig_and_readout) {
      lb[8] = -0.05;
      ub[8] = 0.05;
      p.is_constrained = true;
    }
    int t_off = 0;
    for (int k = 0; k < cam_stride; ++k) {
      if (active[k])
        cd.ambient_to_tangent[k] = int8_t(t_off++);
      else
        cd.ambient_to_tangent[k] = -1;
    }
    cd.tangent_dim = t_off;
    if (cd.tangent_dim > 0) {
      cd.f_blk = int(p.f_blocks.size());
      cd.tangent_pos = f_pos;
      p.f_blocks.push_back({GpuBaFBlockInfo::Camera, int(cid), f_pos, cd.tangent_dim});
      f_pos += cd.tangent_dim;
    }
  }

  // Rig block (at most 1, added iff have_rig && rig_frames > 0 && !fixed_rig_and_readout).
  if (!opt.frames.empty()) {
    if (p.fixed_rig_and_readout && !opt.variable_images.empty()) {
      std::vector<RigFrame> anchor_frames;
      anchor_frames.reserve(opt.frames.size());
      for (const auto& f : opt.frames)
        if (!opt.variable_images.count(f.left) && !opt.variable_images.count(f.right))
          anchor_frames.push_back(f);
      p.have_rig = RigExtrinsic(m, anchor_frames, p.initial_rig) ||
                   RigExtrinsic(m, opt.frames, p.initial_rig);
    } else {
      p.have_rig = RigExtrinsic(m, opt.frames, p.initial_rig);
    }
  }
  if (p.have_rig) {
    for (const auto& f : opt.frames)
      if (p.used_images.count(f.left) && p.used_images.count(f.right))
        ++p.rig_frames;
    if (p.rig_frames > 0 && !p.fixed_rig_and_readout) {
      p.rig_f_blk = int(p.f_blocks.size());
      p.rig_tangent_pos = f_pos;
      p.f_blocks.push_back({GpuBaFBlockInfo::Rig, 0, f_pos, 6});
      f_pos += 6;
    }
  }
  p.total_f_tangent_dim = f_pos;

  // Remap observation image indices to dense indices, sort obs within each track by img_f_blk,
  // and stable-partition tracks by bucket (0, 1, 2).
  std::array<std::vector<size_t>, 3> bucket_indices;
  for (size_t i = 0; i < raw_tracks.size(); ++i) {
    auto& rt = raw_tracks[i];
    for (auto& o : rt.obs) {
      const int dense_img = p.orig_to_dense_img[size_t(o.img_idx)];
      o.img_idx = dense_img;
      o.img_f_blk = p.images[size_t(dense_img)].f_blk;
    }
    std::sort(rt.obs.begin(), rt.obs.end(), [](const GpuBaObs& a, const GpuBaObs& b) {
      if (a.img_f_blk != b.img_f_blk)
        return a.img_f_blk < b.img_f_blk;
      return a.img_idx < b.img_idx;
    });
    for (size_t k = 1; k < rt.obs.size(); ++k) {
      if (rt.obs[k].img_idx == rt.obs[k - 1].img_idx) {
        throw std::runtime_error(
            "GPU BA track contains duplicate image observation (point " +
            std::to_string(rt.pid) + ", image " +
            std::to_string(p.images[size_t(rt.obs[k].img_idx)].orig_image_id) + ")");
      }
    }
    bucket_indices[rt.bucket].push_back(i);
  }

  p.tracks.reserve(raw_tracks.size());
  p.init_points.reserve(raw_tracks.size() * 3);
  p.obs.reserve(p.observations);
  p.planes.reserve(opt.planes.size());
  for (int b = 0; b < 3; ++b) {
    p.bucket_offsets[b] = int(p.tracks.size());
    p.bucket_counts[b] = int(bucket_indices[b].size());
    for (const size_t idx : bucket_indices[b]) {
      const auto& rt = raw_tracks[idx];
      GpuBaTrackMeta tm;
      tm.orig_point_id = rt.pid;
      tm.obs_begin = int(p.obs.size());
      tm.obs_count = int(rt.obs.size());
      tm.plane_begin = int(p.planes.size());
      const auto pit = planes_by_point.find(rt.pid);
      if (pit != planes_by_point.end()) {
        tm.plane_count = int(pit->second.size());
        p.planes.insert(p.planes.end(), pit->second.begin(), pit->second.end());
      }
      tm.is_fixed = rt.is_fixed;
      tm.bucket = rt.bucket;
      p.obs.insert(p.obs.end(), rt.obs.begin(), rt.obs.end());
      if (b == 2) {
        p.bucket2_scratch_offsets.push_back(p.bucket2_obs_total);
        p.bucket2_obs_total += tm.obs_count;
      }
      const auto& xyz = m.points[rt.pid].xyz;
      p.init_points.push_back(xyz.x());
      p.init_points.push_back(xyz.y());
      p.init_points.push_back(xyz.z());
      p.tracks.push_back(tm);
    }
  }
  return p;
}

bool CanUseGpuBa(const GpuBaPackedProblem& packed) {
  if (!packed.has_variable_points || packed.total_f_tangent_dim <= 0)
    return false;
  if (!GpuBaCudaRuntimeReady())
    return false;
  DeviceMemoryInfo mem;
  if (!TryQueryDeviceMemory(mem))
    return false;
  const size_t n_f = packed.f_blocks.size();
  const size_t bitset_words_per_row = (n_f + 31) / 32;
  const size_t base_bytes =
      packed.obs.size() * (sizeof(GpuBaObs) + sizeof(int)) +
      packed.tracks.size() * (sizeof(GpuBaTrackMeta) + 27 * sizeof(double)) +
      packed.planes.size() * (sizeof(GpuBaPlane) + sizeof(int)) +
      size_t(packed.bucket2_obs_total) * 36 * sizeof(double) +
      n_f * bitset_words_per_row * sizeof(uint32_t) +
      size_t(packed.total_f_tangent_dim) * 18 * sizeof(double);
  constexpr size_t kMargin = size_t(512) << 20;
  return mem.free_bytes > base_bytes + kMargin;
}

struct GpuBaPriorSubproblem::Impl {
  // Declared BEFORE ceres::Problem so reverse destruction frees ScaledLoss wrappers first.
  optimization_detail::CameraPriorLossPool loss_pool;
  ceres::Problem problem;
  optimization_detail::CameraPriorStats stats;

  bool shutter = false;
  int num_threads = 1;
  int total_f_tangent_dim = 0;

  // Private ambient storage indexed by ORIGINAL image/camera IDs so host `m`/`shutter` stay clean.
  std::vector<std::array<double, 13>> shutter_images;
  std::array<std::array<double, 9>, 2> shutter_cameras{};
  std::vector<std::array<double, 7>> std_images;
  std::array<std::array<double, 8>, 2> std_cameras{};
  Pose rig;

  std::vector<uint32_t> dense_to_orig_img;
  std::vector<double*> active_param_ptrs;  // exact order of packed.f_blocks
  std::vector<int> f_blk_pos;
  std::vector<int> f_blk_size;
  std::vector<int> col_to_f_blk;
  std::vector<std::pair<int, int>> block_pairs;

  ceres::Problem::EvaluateOptions cost_opts;
  ceres::Problem::EvaluateOptions jac_opts;

  Impl(const GpuBaPackedProblem& packed, const Reconstruction& m,
       const std::array<Camera, 2>& initial, const std::string& stage,
       const OptimizationOptions& opt)
      : shutter(packed.shutter),
        num_threads(std::clamp(ResolveBaWorkers(opt.workers, ActiveHardwareProfile()), 1,
                               std::max(1, ActiveHardwareProfile().logical_cores))),
        total_f_tangent_dim(packed.total_f_tangent_dim),
        rig(packed.initial_rig) {
    dense_to_orig_img.resize(packed.images.size());
    for (size_t i = 0; i < packed.images.size(); ++i)
      dense_to_orig_img[i] = packed.images[i].orig_image_id;

    if (shutter) {
      shutter_images.resize(m.images.size());
      for (size_t di = 0; di < packed.images.size(); ++di) {
        const uint32_t oid = packed.images[di].orig_image_id;
        std::copy_n(packed.init_img_params.data() + di * 13, 13, shutter_images[oid].data());
      }
      for (size_t cid = 0; cid < 2; ++cid)
        std::copy_n(packed.init_cam_params.data() + cid * 9, 9, shutter_cameras[cid].data());
    } else {
      std_images.resize(m.images.size());
      for (size_t di = 0; di < packed.images.size(); ++di) {
        const uint32_t oid = packed.images[di].orig_image_id;
        std::copy_n(packed.init_img_params.data() + di * 7, 7, std_images[oid].data());
      }
      for (size_t cid = 0; cid < 2; ++cid)
        std::copy_n(packed.init_cam_params.data() + cid * 8, 8, std_cameras[cid].data());
    }

    // Register all used image & camera blocks with identical manifolds/constants to optimization.cpp.
    for (const auto& img : packed.images) {
      const uint32_t id = img.orig_image_id;
      if (shutter) {
        double* block = shutter_images[id].data();
        problem.AddParameterBlock(block, 13);
        if (img.tangent_dim == 0) {
          problem.SetParameterBlockConstant(block);
        } else if (!img.pose_var) {
          if (img.v_var)
            problem.SetManifold(block, new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6}));
          else
            problem.SetManifold(block,
                                new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6, 10, 11, 12}));
        } else {
          if (img.v_var) {
            problem.SetManifold(
                block, new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                                  ceres::EuclideanManifold<9>>());
          } else {
            problem.SetManifold(
                block,
                new ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::SubsetManifold>(
                    ceres::EigenQuaternionManifold(), ceres::SubsetManifold(9, {6, 7, 8})));
          }
        }
      } else {
        double* block = std_images[id].data();
        problem.AddParameterBlock(block, 7);
        problem.SetManifold(
            block,
            new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                       ceres::EuclideanManifold<3>>());
        if (img.tangent_dim == 0)
          problem.SetParameterBlockConstant(block);
      }
    }

    for (const uint32_t cid : packed.used_cameras) {
      double* block = shutter ? shutter_cameras[cid].data() : std_cameras[cid].data();
      const int dim = shutter ? 9 : 8;
      problem.AddParameterBlock(block, dim);
      if (packed.fixed_rig_and_readout) {
        problem.SetParameterBlockConstant(block);
      } else if (stage == "fixed") {
        if (shutter)
          problem.SetManifold(block, new ceres::SubsetManifold(9, {0, 1, 2, 3, 4, 5, 6, 7}));
        else
          problem.SetParameterBlockConstant(block);
      } else {
        std::vector<int> fixed;
        if (stage == "focal")
          fixed = {2, 3, 6, 7};
        else if (stage == "radial")
          fixed = {2, 3};
        if (!fixed.empty())
          problem.SetManifold(block, new ceres::SubsetManifold(dim, fixed));
      }
    }

    (void)initial;
    auto img_ptr = [&](uint32_t id) -> double* {
      return shutter ? shutter_images[id].data() : std_images[id].data();
    };
    auto cam_ptr = [&](uint32_t cid) -> double* {
      return shutter ? shutter_cameras[cid].data() : std_cameras[cid].data();
    };
    stats = optimization_detail::AddCameraPriorsToCeresProblem(
        problem, nullptr, loss_pool, m, opt, packed.used_images, packed.used_cameras,
        packed.image_obs_counts, packed.metric, packed.prob_velocity_requested, img_ptr, cam_ptr,
        rig);

    // Build exact active F-block pointer vector matching packed.f_blocks order.
    active_param_ptrs.reserve(packed.f_blocks.size());
    f_blk_pos.resize(packed.f_blocks.size());
    f_blk_size.resize(packed.f_blocks.size());
    col_to_f_blk.resize(size_t(total_f_tangent_dim));
    std::unordered_map<const double*, int> ptr_to_f_blk;
    ptr_to_f_blk.reserve(packed.f_blocks.size() * 2);

    for (size_t b = 0; b < packed.f_blocks.size(); ++b) {
      const auto& fb = packed.f_blocks[b];
      double* ptr = nullptr;
      if (fb.kind == GpuBaFBlockInfo::Image)
        ptr = img_ptr(dense_to_orig_img[size_t(fb.local_idx)]);
      else if (fb.kind == GpuBaFBlockInfo::Camera)
        ptr = cam_ptr(uint32_t(fb.local_idx));
      else
        ptr = rig.params.data();
      active_param_ptrs.push_back(ptr);
      ptr_to_f_blk[ptr] = int(b);
      f_blk_pos[b] = fb.pos;
      f_blk_size[b] = fb.size;
      for (int k = 0; k < fb.size; ++k)
        col_to_f_blk[size_t(fb.pos + k)] = int(b);
    }

    cost_opts.parameter_blocks = active_param_ptrs;
    cost_opts.apply_loss_function = true;
    cost_opts.num_threads = num_threads;
    jac_opts = cost_opts;

    // Collect every active (rb, cb) pair (rb <= cb) coupled by any residual block in problem.
    std::vector<ceres::ResidualBlockId> res_ids;
    problem.GetResidualBlocks(&res_ids);
    std::vector<double*> pbs;
    std::vector<int> row_fblks;
    std::set<std::pair<int, int>> pair_set;
    for (const auto rid : res_ids) {
      pbs.clear();
      problem.GetParameterBlocksForResidualBlock(rid, &pbs);
      row_fblks.clear();
      for (double* ptr : pbs) {
        const auto it = ptr_to_f_blk.find(ptr);
        if (it != ptr_to_f_blk.end())
          row_fblks.push_back(it->second);
      }
      std::sort(row_fblks.begin(), row_fblks.end());
      row_fblks.erase(std::unique(row_fblks.begin(), row_fblks.end()), row_fblks.end());
      for (size_t i = 0; i < row_fblks.size(); ++i)
        for (size_t j = i; j < row_fblks.size(); ++j)
          pair_set.emplace(row_fblks[i], row_fblks[j]);
    }
    block_pairs.assign(pair_set.begin(), pair_set.end());
    pair_to_idx.reserve(block_pairs.size() * 2);
    template_blocks.reserve(block_pairs.size());
    total_block_vals = 0;
    for (const auto& [rb, cb] : block_pairs) {
      const int rsz = f_blk_size[size_t(rb)];
      const int csz = f_blk_size[size_t(cb)];
      pair_to_idx[(uint64_t(uint32_t(rb)) << 32) | uint64_t(uint32_t(cb))] =
          template_blocks.size();
      template_blocks.push_back({rb, cb, rsz, csz, int(total_block_vals)});
      total_block_vals += size_t(rsz) * size_t(csz);
    }
  }

  std::unordered_map<uint64_t, size_t> pair_to_idx;
  std::vector<GpuBaPriorHessianBlock> template_blocks;
  size_t total_block_vals = 0;
};

GpuBaPriorSubproblem::GpuBaPriorSubproblem(const GpuBaPackedProblem& packed,
                                           const Reconstruction& m,
                                           const std::array<Camera, 2>& initial,
                                           const std::string& stage,
                                           const OptimizationOptions& opt)
    : impl_(std::make_unique<Impl>(packed, m, initial, stage, opt)) {}

GpuBaPriorSubproblem::~GpuBaPriorSubproblem() = default;

void GpuBaPriorSubproblem::SetState(const std::vector<double>& img_params,
                                    const std::array<double, 18>& cam_params, const Pose& rig) {
  if (impl_->shutter) {
    for (size_t di = 0; di < impl_->dense_to_orig_img.size(); ++di) {
      const uint32_t oid = impl_->dense_to_orig_img[di];
      std::copy_n(img_params.data() + di * 13, 13, impl_->shutter_images[oid].data());
    }
    for (size_t cid = 0; cid < 2; ++cid)
      std::copy_n(cam_params.data() + cid * 9, 9, impl_->shutter_cameras[cid].data());
  } else {
    for (size_t di = 0; di < impl_->dense_to_orig_img.size(); ++di) {
      const uint32_t oid = impl_->dense_to_orig_img[di];
      std::copy_n(img_params.data() + di * 7, 7, impl_->std_images[oid].data());
    }
    for (size_t cid = 0; cid < 2; ++cid)
      std::copy_n(cam_params.data() + cid * 8, 8, impl_->std_cameras[cid].data());
  }
  impl_->rig = rig;
}

bool GpuBaPriorSubproblem::EvaluateCost(double* out_cost) {
  if (impl_->problem.NumResidualBlocks() == 0) {
    *out_cost = 0.0;
    return true;
  }
  return impl_->problem.Evaluate(impl_->cost_opts, out_cost, nullptr, nullptr, nullptr);
}

bool GpuBaPriorSubproblem::EvaluateLinearized(const std::vector<double>& s_f, double* out_cost,
                                              std::vector<double>* out_grad,
                                              std::vector<double>* out_diag,
                                              GpuBaPriorHessianBlocks* out_blocks) {
  const int n = impl_->total_f_tangent_dim;
  out_grad->assign(size_t(n), 0.0);
  out_diag->assign(size_t(n), 0.0);
  out_blocks->blocks.clear();
  out_blocks->values.clear();
  if (impl_->problem.NumResidualBlocks() == 0) {
    *out_cost = 0.0;
    return true;
  }

  ceres::CRSMatrix jac;
  if (!impl_->problem.Evaluate(impl_->jac_opts, out_cost, nullptr, out_grad, &jac))
    return false;
  if (jac.num_cols != n || int(out_grad->size()) != n)
    throw std::runtime_error("PriorSubproblem tangent dimension mismatch (" +
                             std::to_string(jac.num_cols) + " vs " + std::to_string(n) + ")");

  // Apply Jacobi column scaling s_f to gradient.
  for (int i = 0; i < n; ++i)
    (*out_grad)[size_t(i)] *= s_f[size_t(i)];

  // Reuse pre-built block metadata and accumulate J_p^T J_p at block-span granularity
  // (1 hash lookup per (bi, bj) block pair per row instead of per scalar entry).
  out_blocks->blocks = impl_->template_blocks;
  out_blocks->values.assign(impl_->total_block_vals, 0.0);

  struct RowSpan {
    int blk;
    int beg;
    int end;
  };
  RowSpan spans[16];
  std::vector<RowSpan> overflow_spans;
  for (int r = 0; r < jac.num_rows; ++r) {
    const int beg = jac.rows[size_t(r)];
    const int end = jac.rows[size_t(r + 1)];
    if (beg >= end)
      continue;
    int n_spans = 0;
    overflow_spans.clear();
    int k = beg;
    while (k < end) {
      const int b = impl_->col_to_f_blk[size_t(jac.cols[size_t(k)])];
      const int sb = k++;
      while (k < end && impl_->col_to_f_blk[size_t(jac.cols[size_t(k)])] == b)
        ++k;
      if (n_spans < 16)
        spans[n_spans++] = {b, sb, k};
      else {
        if (overflow_spans.empty())
          overflow_spans.assign(spans, spans + 16);
        overflow_spans.push_back({b, sb, k});
      }
    }
    const RowSpan* sp_ptr = overflow_spans.empty() ? spans : overflow_spans.data();
    const int sp_cnt = overflow_spans.empty() ? n_spans : int(overflow_spans.size());

    for (int si = 0; si < sp_cnt; ++si) {
      const int bi = sp_ptr[si].blk;
      const int pi = impl_->f_blk_pos[size_t(bi)];
      for (int i = sp_ptr[si].beg; i < sp_ptr[si].end; ++i) {
        const int ci = jac.cols[size_t(i)];
        const double vi = jac.values[size_t(i)] * s_f[size_t(ci)];
        (*out_diag)[size_t(ci)] += vi * vi;
      }
      for (int sj = 0; sj < sp_cnt; ++sj) {
        const int bj = sp_ptr[sj].blk;
        if (bi > bj)
          continue;
        const auto it =
            impl_->pair_to_idx.find((uint64_t(uint32_t(bi)) << 32) | uint64_t(uint32_t(bj)));
        if (it == impl_->pair_to_idx.end())
          throw std::runtime_error("PriorSubproblem encountered unlisted block pair");
        const auto& blk = out_blocks->blocks[it->second];
        double* dst = out_blocks->values.data() + blk.data_offset;
        const int pj = impl_->f_blk_pos[size_t(bj)];
        const int csz = blk.c_size;
        for (int i = sp_ptr[si].beg; i < sp_ptr[si].end; ++i) {
          const int ci = jac.cols[size_t(i)];
          const double vi = jac.values[size_t(i)] * s_f[size_t(ci)];
          double* row_dst = dst + (ci - pi) * csz;
          for (int j = sp_ptr[sj].beg; j < sp_ptr[sj].end; ++j) {
            const int cj = jac.cols[size_t(j)];
            row_dst[cj - pj] += vi * (jac.values[size_t(j)] * s_f[size_t(cj)]);
          }
        }
      }
    }
  }
  return true;
}

const std::vector<std::pair<int, int>>& GpuBaPriorSubproblem::BlockPairs() const {
  return impl_->block_pairs;
}
size_t GpuBaPriorSubproblem::RelativePositionCount() const {
  return impl_->stats.relative_position_count;
}
size_t GpuBaPriorSubproblem::BodyRelativePositionCount() const {
  return impl_->stats.body_relative_position_count;
}
size_t GpuBaPriorSubproblem::ShutterVelocityPriorCount() const {
  return impl_->stats.shutter_velocity_prior_count;
}
size_t GpuBaPriorSubproblem::KinematicPairCount() const {
  return impl_->stats.kinematic_pair_count;
}
size_t GpuBaPriorSubproblem::RelativeRotationCount() const {
  return impl_->stats.relative_rotation_count;
}
size_t GpuBaPriorSubproblem::RigFrames() const { return impl_->stats.rig_frames; }
bool GpuBaPriorSubproblem::HasResiduals() const { return impl_->problem.NumResidualBlocks() > 0; }

int ResolveGpuBaMaxCoarseDim(size_t free_vram_bytes) {
  constexpr size_t kLargeCoarseVramThreshold = size_t(1024) << 20;  // 1 GiB free VRAM margin
  return free_vram_bytes >= kLargeCoarseVramThreshold ? 3072 : 2048;
}

GpuBaCoarsePlan SelectAdaptiveBcjCoarsePlan(
    size_t free_vram_bytes,
    const std::function<std::pair<int, int>(int cluster_dim)>& build_and_measure) {
  constexpr std::array<int, 4> kCandidateClusterDims = {96, 192, 288, 384};
  constexpr int kOneLevelFallbackClusterDim = 192;
  const int max_coarse_dim = ResolveGpuBaMaxCoarseDim(free_vram_bytes);
  GpuBaCoarsePlan plan;
  plan.max_coarse_dim = max_coarse_dim;
  for (int cdim : kCandidateClusterDims) {
    const auto [num_coarse_clusters, global_dim] = build_and_measure(cdim);
    const int coarse_dim = num_coarse_clusters > 0 ? (num_coarse_clusters * 6 + global_dim) : 0;
    if (num_coarse_clusters <= 0) {
      plan.cluster_dim = cdim;
      plan.coarse_clusters = 0;
      plan.global_dim = global_dim;
      plan.coarse_dim = 0;
      plan.use_coarse = false;
      return plan;
    }
    if (coarse_dim <= max_coarse_dim) {
      plan.cluster_dim = cdim;
      plan.coarse_clusters = num_coarse_clusters;
      plan.global_dim = global_dim;
      plan.coarse_dim = coarse_dim;
      plan.use_coarse = true;
      return plan;
    }
  }
  plan.cluster_dim = kOneLevelFallbackClusterDim;
  plan.coarse_clusters = 0;
  plan.global_dim = 0;
  plan.coarse_dim = 0;
  plan.use_coarse = false;
  return plan;
}

namespace {

struct GpuBaCudaDeleter {
  void operator()(GpuBaCudaState* p) const noexcept { GpuBaDestroyState(p); }
};
using UniqueGpuBaCudaState = std::unique_ptr<GpuBaCudaState, GpuBaCudaDeleter>;

int64_t LookupUpperOffsetHost(const std::vector<int>& row_ptr, const std::vector<int>& col_blk,
                              const std::vector<int64_t>& val_offset, int rb, int cb) {
  if (rb > cb)
    std::swap(rb, cb);
  const int beg = row_ptr[size_t(rb)];
  const int end = row_ptr[size_t(rb + 1)];
  const auto it = std::lower_bound(col_blk.begin() + beg, col_blk.begin() + end, cb);
  if (it == col_blk.begin() + end || *it != cb)
    throw std::runtime_error("GPU BA missing S_upper block (" + std::to_string(rb) + "," +
                             std::to_string(cb) + ")");
  return val_offset[size_t(it - col_blk.begin())];
}

struct PriorScatterPlan {
  std::vector<int64_t> s_offsets;
  std::vector<int> r_sizes;
  std::vector<int> c_sizes;
  std::vector<int> val_offsets;
};

PriorScatterPlan BuildPriorScatterPlan(const GpuBaPriorHessianBlocks& h_blocks,
                                       const std::vector<int>& row_ptr,
                                       const std::vector<int>& col_blk,
                                       const std::vector<int64_t>& val_offset) {
  PriorScatterPlan plan;
  plan.s_offsets.reserve(h_blocks.blocks.size());
  plan.r_sizes.reserve(h_blocks.blocks.size());
  plan.c_sizes.reserve(h_blocks.blocks.size());
  plan.val_offsets.reserve(h_blocks.blocks.size());
  for (const auto& b : h_blocks.blocks) {
    plan.s_offsets.push_back(LookupUpperOffsetHost(row_ptr, col_blk, val_offset, b.rb, b.cb));
    plan.r_sizes.push_back(b.r_size);
    plan.c_sizes.push_back(b.c_size);
    plan.val_offsets.push_back(b.data_offset);
  }
  return plan;
}

}  // namespace

GpuBaDebugSnapshot InspectGpuBaNormalEquationsForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius,
    const std::vector<Eigen::Vector3d>* shifted_points) {
  GpuBaDebugSnapshot out;
  const GpuBaPackedProblem packed = PackGpuBaProblem(m, initial, stage, opt);
  GpuBaPriorSubproblem prior(packed, m, initial, stage, opt);

  std::vector<int> f_pos(packed.f_blocks.size()), f_size(packed.f_blocks.size());
  for (size_t i = 0; i < packed.f_blocks.size(); ++i) {
    f_pos[i] = packed.f_blocks[i].pos;
    f_size[i] = packed.f_blocks[i].size;
  }
  std::vector<int> pr_rb, pr_cb;
  pr_rb.reserve(prior.BlockPairs().size());
  pr_cb.reserve(prior.BlockPairs().size());
  for (const auto& [rb, cb] : prior.BlockPairs()) {
    pr_rb.push_back(rb);
    pr_cb.push_back(cb);
  }

  GpuBaCudaInitDesc desc{};
  desc.shutter = packed.shutter;
  desc.num_tracks = int(packed.tracks.size());
  for (int i = 0; i < 3; ++i) {
    desc.bucket_offsets[i] = packed.bucket_offsets[i];
    desc.bucket_counts[i] = packed.bucket_counts[i];
  }
  desc.bucket2_obs_total = packed.bucket2_obs_total;
  desc.bucket2_scratch_offsets =
      packed.bucket2_scratch_offsets.empty() ? nullptr : packed.bucket2_scratch_offsets.data();
  desc.tracks = packed.tracks.data();
  desc.obs = packed.obs.data();
  desc.num_obs = int(packed.obs.size());
  desc.planes = packed.planes.empty() ? nullptr : packed.planes.data();
  desc.num_planes = int(packed.planes.size());
  desc.images = packed.images.data();
  desc.num_images = int(packed.images.size());
  desc.cameras[0] = packed.cameras[0];
  desc.cameras[1] = packed.cameras[1];
  desc.f_blk_pos = f_pos.data();
  desc.f_blk_size = f_size.data();
  desc.num_f_blocks = int(packed.f_blocks.size());
  desc.total_f_tangent_dim = packed.total_f_tangent_dim;
  desc.init_points = packed.init_points.data();
  desc.init_img_params = packed.init_img_params.data();
  desc.init_cam_params = packed.init_cam_params.data();
  desc.prior_pairs_rb = pr_rb.empty() ? nullptr : pr_rb.data();
  desc.prior_pairs_cb = pr_cb.empty() ? nullptr : pr_cb.data();
  desc.num_prior_pairs = int(pr_rb.size());
  desc.plane_gate_over_sigma = PlaneGate / PlaneBaseSigma;

  UniqueGpuBaCudaState st(GpuBaCreateState());
  int num_upper = 0;
  int64_t s_nnz = 0;
  if (!GpuBaInitStaticAndBuildUpperCsr(st.get(), desc, &num_upper, &s_nnz))
    return out;

  std::vector<int> row_ptr(packed.f_blocks.size() + 1, 0);
  std::vector<int> col_blk(static_cast<size_t>(num_upper), 0);
  std::vector<int64_t> val_offset(static_cast<size_t>(num_upper), 0);
  GpuBaCopyUpperCsrMetaToHost(st.get(), row_ptr.data(), col_blk.data(), val_offset.data());

  if (shifted_points) {
    std::vector<double> pts(packed.tracks.size() * 3);
    for (size_t ti = 0; ti < packed.tracks.size(); ++ti) {
      const Eigen::Vector3d& p3 = (*shifted_points)[packed.tracks[ti].orig_point_id];
      pts[ti * 3 + 0] = p3.x();
      pts[ti * 3 + 1] = p3.y();
      pts[ti * 3 + 2] = p3.z();
    }
    GpuBaUploadState(st.get(), pts.data(), nullptr, nullptr);
  }

  // Step 1: Iter-0 unscaled diag -> Jacobi column scaling s_pt & s_f
  std::vector<double> ones(size_t(packed.total_f_tangent_dim), 1.0);
  double prior_cost0 = 0.0;
  std::vector<double> prior_grad0, prior_diag0;
  GpuBaPriorHessianBlocks prior_blocks0;
  if (!prior.EvaluateLinearized(ones, &prior_cost0, &prior_grad0, &prior_diag0, &prior_blocks0))
    return out;

  double obs_cost0 = 0.0;
  std::vector<double> s_f(size_t(packed.total_f_tangent_dim), 1.0);
  if (!GpuBaEvalCostGradDiag(st.get(), prior_diag0.data(), true, &obs_cost0, nullptr, nullptr,
                             s_f.data()))
    return out;

  // Step 2: Scaled prior linearization + fused GPU elimination
  double prior_cost = 0.0;
  std::vector<double> prior_grad, prior_diag;
  GpuBaPriorHessianBlocks prior_blocks;
  if (!prior.EvaluateLinearized(s_f, &prior_cost, &prior_grad, &prior_diag, &prior_blocks))
    return out;
  const PriorScatterPlan plan = BuildPriorScatterPlan(prior_blocks, row_ptr, col_blk, val_offset);

  double obs_cost = 0.0;
  if (!GpuBaLinearizeAndEliminate(
          st.get(), radius, false, plan.s_offsets.empty() ? nullptr : plan.s_offsets.data(),
          plan.r_sizes.empty() ? nullptr : plan.r_sizes.data(),
          plan.c_sizes.empty() ? nullptr : plan.c_sizes.data(),
          plan.val_offsets.empty() ? nullptr : plan.val_offsets.data(),
          int(prior_blocks.blocks.size()),
          prior_blocks.values.empty() ? nullptr : prior_blocks.values.data(),
          int(prior_blocks.values.size()), prior_grad.data(), prior_diag.data(), &obs_cost))
    return out;

  const int N = packed.total_f_tangent_dim;
  std::vector<double> h_s_vals(size_t(s_nnz), 0.0);
  out.f_dim = N;
  out.cost = obs_cost + prior_cost;
  out.g_z = Eigen::VectorXd::Zero(N);
  out.g_red = Eigen::VectorXd::Zero(N);
  out.diag_FtF = Eigen::VectorXd::Zero(N);
  GpuBaDownloadDebugState(st.get(), h_s_vals.data(), out.g_z.data(), out.g_red.data(),
                          out.diag_FtF.data());

  // Expand upper-triangular Block-CSR to full symmetric dense matrix for direct Frobenius check.
  out.S = Eigen::MatrixXd::Zero(N, N);
  for (int rb = 0; rb < int(packed.f_blocks.size()); ++rb) {
    const int r0 = f_pos[size_t(rb)];
    const int rsz = f_size[size_t(rb)];
    for (int k = row_ptr[size_t(rb)]; k < row_ptr[size_t(rb + 1)]; ++k) {
      const int cb = col_blk[size_t(k)];
      const int c0 = f_pos[size_t(cb)];
      const int csz = f_size[size_t(cb)];
      const double* blk = h_s_vals.data() + val_offset[size_t(k)];
      for (int r = 0; r < rsz; ++r) {
        for (int c = 0; c < csz; ++c) {
          const double v = blk[r * csz + c];
          out.S(r0 + r, c0 + c) = v;
          if (rb != cb)
            out.S(c0 + c, r0 + r) = v;
        }
      }
    }
  }
  out.eval_ok = true;
  return out;
}

GpuBaDebugSnapshot InspectCeresNormalEquationsForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius,
    const std::vector<Eigen::Vector3d>* shifted_points) {
  using namespace optimization_detail;
  GpuBaDebugSnapshot out;
  const GpuBaPackedProblem packed = PackGpuBaProblem(m, initial, stage, opt);

  ceres::CauchyLoss plane_loss(PlaneGate / PlaneBaseSigma);
  CameraPriorLossPool loss_pool;
  ceres::Problem problem;
  auto* huber_loss = new ceres::HuberLoss(2.0);

  // Private parameter copies matching packed initial state.
  std::vector<Eigen::Vector3d> pts(m.points.size());
  for (size_t i = 0; i < m.points.size(); ++i)
    pts[i] = m.points[i].xyz;
  std::vector<std::array<double, 13>> sh_imgs(m.images.size());
  std::array<std::array<double, 9>, 2> sh_cams{};
  std::vector<std::array<double, 7>> std_imgs(m.images.size());
  std::array<std::array<double, 8>, 2> std_cams{};
  for (size_t di = 0; di < packed.images.size(); ++di) {
    const uint32_t oid = packed.images[di].orig_image_id;
    if (packed.shutter)
      std::copy_n(packed.init_img_params.data() + di * 13, 13, sh_imgs[oid].data());
    else
      std::copy_n(packed.init_img_params.data() + di * 7, 7, std_imgs[oid].data());
  }
  for (size_t cid = 0; cid < 2; ++cid) {
    if (packed.shutter)
      std::copy_n(packed.init_cam_params.data() + cid * 9, 9, sh_cams[cid].data());
    else
      std::copy_n(packed.init_cam_params.data() + cid * 8, 8, std_cams[cid].data());
  }
  auto img_ptr = [&](uint32_t oid) -> double* {
    return packed.shutter ? sh_imgs[oid].data() : std_imgs[oid].data();
  };
  auto cam_ptr = [&](uint32_t cid) -> double* {
    return packed.shutter ? sh_cams[cid].data() : std_cams[cid].data();
  };

  std::vector<double*> var_pt_ptrs;
  for (const auto& tr : packed.tracks) {
    double* p_ptr = pts[tr.orig_point_id].data();
    for (int k = 0; k < tr.obs_count; ++k) {
      const auto& o = packed.obs[size_t(tr.obs_begin + k)];
      const uint32_t oid = packed.images[size_t(o.img_idx)].orig_image_id;
      const uint32_t cid = packed.images[size_t(o.img_idx)].cam_id;
      const Eigen::Vector2d px(o.px, o.py);
      if (packed.shutter) {
        problem.AddResidualBlock(new ShutterReprojection(px, o.s), huber_loss, img_ptr(oid), p_ptr,
                                 cam_ptr(cid));
        if (o.depth_gain > 0.0)
          problem.AddResidualBlock(new Depth<13>(o.depth_min, o.depth_gain), nullptr, img_ptr(oid),
                                   p_ptr);
      } else {
        problem.AddResidualBlock(new Reprojection(px), huber_loss, img_ptr(oid), p_ptr,
                                 cam_ptr(cid));
        if (o.depth_gain > 0.0)
          problem.AddResidualBlock(new Depth<7>(o.depth_min, o.depth_gain), nullptr, img_ptr(oid),
                                   p_ptr);
      }
    }
    if (tr.is_fixed)
      problem.SetParameterBlockConstant(p_ptr);
    else
      var_pt_ptrs.push_back(p_ptr);
  }
  for (const auto& pl : opt.planes) {
    if (pl.point < pts.size() && problem.HasParameterBlock(pts[pl.point].data()) &&
        pl.sigma > 0.0) {
      const double sc = PlaneBaseSigma / pl.sigma;
      problem.AddResidualBlock(
          new PlaneCost(pl.center, pl.normal, PlaneBaseSigma),
          new ceres::ScaledLoss(&plane_loss, sc * sc, ceres::DO_NOT_TAKE_OWNERSHIP),
          pts[pl.point].data());
    }
  }
  // Configure image & camera manifolds/constants identically.
  for (const auto& img : packed.images) {
    double* block = img_ptr(img.orig_image_id);
    if (!problem.HasParameterBlock(block))
      problem.AddParameterBlock(block, packed.shutter ? 13 : 7);
    if (packed.shutter) {
      if (img.tangent_dim == 0)
        problem.SetParameterBlockConstant(block);
      else if (!img.pose_var) {
        if (img.v_var)
          problem.SetManifold(block, new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6}));
        else
          problem.SetManifold(block,
                              new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6, 10, 11, 12}));
      } else if (img.v_var) {
        problem.SetManifold(
            block, new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                              ceres::EuclideanManifold<9>>());
      } else {
        problem.SetManifold(
            block,
            new ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::SubsetManifold>(
                ceres::EigenQuaternionManifold(), ceres::SubsetManifold(9, {6, 7, 8})));
      }
    } else {
      problem.SetManifold(
          block,
          new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                     ceres::EuclideanManifold<3>>());
      if (img.tangent_dim == 0)
        problem.SetParameterBlockConstant(block);
    }
  }
  for (const uint32_t cid : packed.used_cameras) {
    double* block = cam_ptr(cid);
    const int dim = packed.shutter ? 9 : 8;
    if (!problem.HasParameterBlock(block))
      problem.AddParameterBlock(block, dim);
    if (packed.fixed_rig_and_readout)
      problem.SetParameterBlockConstant(block);
    else if (stage == "fixed") {
      if (packed.shutter)
        problem.SetManifold(block, new ceres::SubsetManifold(9, {0, 1, 2, 3, 4, 5, 6, 7}));
      else
        problem.SetParameterBlockConstant(block);
    } else {
      std::vector<int> fixed;
      if (stage == "focal")
        fixed = {2, 3, 6, 7};
      else if (stage == "radial")
        fixed = {2, 3};
      if (!fixed.empty())
        problem.SetManifold(block, new ceres::SubsetManifold(dim, fixed));
    }
  }
  Pose rig = packed.initial_rig;
  AddCameraPriorsToCeresProblem(problem, nullptr, loss_pool, m, opt, packed.used_images,
                                packed.used_cameras, packed.image_obs_counts, packed.metric,
                                packed.prob_velocity_requested, img_ptr, cam_ptr, rig);

  if (shifted_points)
    pts = *shifted_points;

  // Parameter order: [variable points (3 each), active F blocks in exact packed.f_blocks order].
  ceres::Problem::EvaluateOptions eopts;
  eopts.apply_loss_function = true;
  eopts.num_threads = 1;
  eopts.parameter_blocks = var_pt_ptrs;
  for (const auto& fb : packed.f_blocks) {
    if (fb.kind == GpuBaFBlockInfo::Image)
      eopts.parameter_blocks.push_back(img_ptr(packed.images[size_t(fb.local_idx)].orig_image_id));
    else if (fb.kind == GpuBaFBlockInfo::Camera)
      eopts.parameter_blocks.push_back(cam_ptr(uint32_t(fb.local_idx)));
    else
      eopts.parameter_blocks.push_back(rig.params.data());
  }

  double cost = 0.0;
  std::vector<double> grad;
  ceres::CRSMatrix jac_crs;
  if (!problem.Evaluate(eopts, &cost, nullptr, &grad, &jac_crs))
    return out;

  const int n_y = int(var_pt_ptrs.size()) * 3;
  const int n_f = packed.total_f_tangent_dim;
  const int n_tot = n_y + n_f;
  if (jac_crs.num_cols != n_tot)
    throw std::runtime_error("Ceres reference column count mismatch");

  // Compute unscaled col_sq_norm -> Jacobi scaling s = 1/(1+sqrt(diag0)).
  Eigen::VectorXd diag0 = Eigen::VectorXd::Zero(n_tot);
  for (int r = 0; r < jac_crs.num_rows; ++r) {
    for (int k = jac_crs.rows[size_t(r)]; k < jac_crs.rows[size_t(r + 1)]; ++k) {
      const double v = jac_crs.values[size_t(k)];
      diag0[jac_crs.cols[size_t(k)]] += v * v;
    }
  }
  Eigen::VectorXd s(n_tot);
  for (int i = 0; i < n_tot; ++i)
    s[i] = 1.0 / (1.0 + std::sqrt(std::max(0.0, diag0[i])));

  // Assemble scaled normal equations H = J_s^T J_s and g = diag(s) * grad.
  Eigen::VectorXd g_s(n_tot);
  for (int i = 0; i < n_tot; ++i)
    g_s[i] = grad[size_t(i)] * s[i];
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n_tot, n_tot);
  for (int r = 0; r < jac_crs.num_rows; ++r) {
    const int beg = jac_crs.rows[size_t(r)];
    const int end = jac_crs.rows[size_t(r + 1)];
    for (int i = beg; i < end; ++i) {
      const int ci = jac_crs.cols[size_t(i)];
      const double vi = jac_crs.values[size_t(i)] * s[ci];
      for (int j = beg; j < end; ++j) {
        const int cj = jac_crs.cols[size_t(j)];
        const double vj = jac_crs.values[size_t(j)] * s[cj];
        H(ci, cj) += vi * vj;
      }
    }
  }

  Eigen::MatrixXd H_yy = H.topLeftCorner(n_y, n_y);
  Eigen::MatrixXd H_yz = H.topRightCorner(n_y, n_f);
  Eigen::MatrixXd H_zz = H.bottomRightCorner(n_f, n_f);
  Eigen::VectorXd g_y = g_s.head(n_y);
  Eigen::VectorXd g_z = g_s.tail(n_f);
  Eigen::VectorXd diag_FtF = H_zz.diagonal();

  // Exact block-diagonal 3x3 point elimination with Ceres LM damping.
  Eigen::MatrixXd S = H_zz;
  for (int i = 0; i < n_f; ++i)
    S(i, i) += std::clamp(diag_FtF[i], 1e-6, 1e32) / radius;
  Eigen::VectorXd g_red = g_z;
  for (int p = 0; p < int(var_pt_ptrs.size()); ++p) {
    Eigen::Matrix3d E = H_yy.block<3, 3>(p * 3, p * 3);
    for (int a = 0; a < 3; ++a)
      E(a, a) += std::clamp(E(a, a), 1e-6, 1e32) / radius;
    const Eigen::Matrix3d invE = E.llt().solve(Eigen::Matrix3d::Identity());
    const Eigen::MatrixXd EF = H_yz.middleRows<3>(p * 3);
    S.noalias() -= EF.transpose() * invE * EF;
    g_red.noalias() -= EF.transpose() * (invE * g_y.segment<3>(p * 3));
  }

  out.eval_ok = true;
  out.f_dim = n_f;
  out.cost = cost;
  out.g_z = std::move(g_z);
  out.g_red = std::move(g_red);
  out.diag_FtF = std::move(diag_FtF);
  out.S = std::move(S);
  return out;
}

namespace {

std::vector<int> BuildPoseImageBlockFlags(const GpuBaPackedProblem& packed) {
  std::vector<int> flags(packed.f_blocks.size(), 0);
  for (size_t i = 0; i < packed.f_blocks.size(); ++i) {
    const auto& fb = packed.f_blocks[i];
    if (fb.kind == GpuBaFBlockInfo::Image && fb.local_idx >= 0 &&
        size_t(fb.local_idx) < packed.images.size() &&
        packed.images[size_t(fb.local_idx)].pose_var != 0)
      flags[i] = 1;
  }
  return flags;
}

// Reusable bridge between GPU S_upper and CPU geosun_ceres::BorderedClusterJacobiCore.
class GpuBaBcjBridge {
 public:
  void InitStructure(GpuBaCudaState* st, const std::vector<int>& f_blk_size,
                     const std::vector<int>& f_blk_pos, const std::vector<int>& f_blk_is_pose_img,
                     const std::vector<int>& row_ptr, const std::vector<int>& col_blk,
                     const std::vector<int64_t>& val_offset) {
    const int n_blocks = int(f_blk_size.size());
    const int num_upper = int(col_blk.size());
    std::vector<double> norms(size_t(num_upper), 0.0);
    GpuBaComputeBlockFrobeniusNorms(st, norms.data());

    std::vector<double> diag_norm(size_t(n_blocks), 0.0);
    for (int rb = 0; rb < n_blocks; ++rb) {
      for (int k = row_ptr[size_t(rb)]; k < row_ptr[size_t(rb + 1)]; ++k) {
        if (col_blk[size_t(k)] == rb) {
          diag_norm[size_t(rb)] = norms[size_t(k)];
          break;
        }
      }
    }
    std::vector<std::tuple<int, int, double>> edges;
    edges.reserve(size_t(num_upper));
    for (int rb = 0; rb < n_blocks; ++rb) {
      for (int k = row_ptr[size_t(rb)]; k < row_ptr[size_t(rb + 1)]; ++k) {
        const int cb = col_blk[size_t(k)];
        if (cb > rb && norms[size_t(k)] > 0.0) {
          const double denom =
              std::sqrt(std::max(diag_norm[size_t(rb)] * diag_norm[size_t(cb)], 1e-24));
          edges.emplace_back(rb, cb, norms[size_t(k)] / denom);
        }
      }
    }
    DeviceMemoryInfo mem;
    const size_t free_vram_bytes = TryQueryDeviceMemory(mem) ? mem.free_bytes : 0;
    int last_built_cdim = -1;
    std::vector<int> block_cluster_ids;
    std::vector<int> block_global_off;
    int num_coarse_clusters = 0;
    int g_off = 0;
    auto build_and_measure = [&](int cdim) -> std::pair<int, int> {
      core_.BuildStructureFromEdges(f_blk_size, f_blk_pos, edges, cdim, 48);
      last_built_cdim = cdim;
      block_cluster_ids.assign(size_t(n_blocks), -1);
      block_global_off.assign(size_t(n_blocks), -1);
      num_coarse_clusters = 0;
      for (const auto& c : core_.Clusters()) {
        int pose_count = 0;
        for (int bi : c.blocks)
          if (f_blk_is_pose_img[size_t(bi)] != 0)
            ++pose_count;
        if (pose_count == 0)
          continue;
        const int cid = num_coarse_clusters++;
        for (int bi : c.blocks)
          if (f_blk_is_pose_img[size_t(bi)] != 0)
            block_cluster_ids[size_t(bi)] = cid;
      }
      g_off = 0;
      for (int bg : core_.GlobalBlocks()) {
        block_global_off[size_t(bg)] = g_off;
        g_off += f_blk_size[size_t(bg)];
      }
      return {num_coarse_clusters, g_off};
    };
    const GpuBaCoarsePlan coarse_plan =
        SelectAdaptiveBcjCoarsePlan(free_vram_bytes, build_and_measure);
    if (!coarse_plan.use_coarse && last_built_cdim != coarse_plan.cluster_dim)
      (void)build_and_measure(coarse_plan.cluster_dim);
    cluster_dim_ = coarse_plan.cluster_dim;

    // Collect the exact minimal set of upper-triangle blocks queried by UpdateValuesFromCallback.
    std::vector<std::pair<int, int>> needed;
    const auto& clusters = core_.Clusters();
    const auto& globals = core_.GlobalBlocks();
    for (const auto& c : clusters) {
      for (size_t i = 0; i < c.blocks.size(); ++i) {
        for (size_t j = i; j < c.blocks.size(); ++j)
          needed.emplace_back(c.blocks[i], c.blocks[j]);
        for (int bg : globals)
          needed.emplace_back(std::min(c.blocks[i], bg), std::max(c.blocks[i], bg));
      }
    }
    for (size_t i = 0; i < globals.size(); ++i)
      for (size_t j = i; j < globals.size(); ++j)
        needed.emplace_back(globals[i], globals[j]);
    std::sort(needed.begin(), needed.end());
    needed.erase(std::unique(needed.begin(), needed.end()), needed.end());

    std::vector<int64_t> g_s_off;
    std::vector<int> g_dst_off, g_len;
    g_s_off.reserve(needed.size());
    g_dst_off.reserve(needed.size());
    g_len.reserve(needed.size());
    gather_map_.clear();
    gather_map_.reserve(needed.size() * 2);

    int total_doubles = 0;
    for (const auto& [rb, cb] : needed) {
      const int beg = row_ptr[size_t(rb)];
      const int end = row_ptr[size_t(rb + 1)];
      const auto it = std::lower_bound(col_blk.begin() + beg, col_blk.begin() + end, cb);
      if (it == col_blk.begin() + end || *it != cb)
        continue;
      const int64_t s_off = val_offset[size_t(it - col_blk.begin())];
      const int len = f_blk_size[size_t(rb)] * f_blk_size[size_t(cb)];
      g_s_off.push_back(s_off);
      g_dst_off.push_back(total_doubles);
      g_len.push_back(len);
      gather_map_.emplace((uint64_t(uint32_t(rb)) << 32) | uint64_t(uint32_t(cb)), total_doubles);
      total_doubles += len;
    }
    h_gather_buf_.assign(size_t(total_doubles), 0.0);

    GpuBaInitBcjGpu(st, g_s_off.empty() ? nullptr : g_s_off.data(),
                    g_dst_off.empty() ? nullptr : g_dst_off.data(),
                    g_len.empty() ? nullptr : g_len.data(), int(g_s_off.size()), total_doubles,
                    core_.CsrRows().data(),
                    core_.CsrCols().empty() ? nullptr : core_.CsrCols().data(), core_.CsrNnz(),
                    core_.GlobalDim());

    if (coarse_plan.use_coarse) {
      GpuBaInitCoarseSpace(st, block_cluster_ids.data(), coarse_plan.coarse_clusters,
                           block_global_off.data(), coarse_plan.global_dim,
                           coarse_plan.max_coarse_dim);
      has_coarse_ = true;
      coarse_dim_ = coarse_plan.coarse_dim;
    } else {
      has_coarse_ = false;
      coarse_dim_ = 0;
    }
    coarse_ready_ = false;
    initialized_ = true;
  }

  void UpdateNumeric(GpuBaCudaState* st, int workers) {
    if (!initialized_)
      throw std::runtime_error("GpuBaBcjBridge::UpdateNumeric called before InitStructure");
    GpuBaGatherBcjBlocks(st, h_gather_buf_.empty() ? nullptr : h_gather_buf_.data());

    using RowMajorMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    auto fetch_upper = [&](int rb, int cb, Eigen::Block<Eigen::MatrixXd> dst) -> bool {
      const auto it =
          gather_map_.find((uint64_t(uint32_t(rb)) << 32) | uint64_t(uint32_t(cb)));
      if (it == gather_map_.end())
        return false;
      const double* src = h_gather_buf_.data() + it->second;
      dst = Eigen::Map<const RowMajorMat>(src, dst.rows(), dst.cols());
      return true;
    };
    auto parallel_for = [&](int count, auto&& fn) {
      const int w = std::clamp(workers, 1, std::max(1, count));
      if (w <= 1 || count <= 1) {
        for (int i = 0; i < count; ++i)
          fn(i);
        return;
      }
      std::vector<std::thread> pool;
      pool.reserve(size_t(w));
      for (int t = 0; t < w; ++t) {
        pool.emplace_back([&, t]() {
          for (int i = t; i < count; i += w)
            fn(i);
        });
      }
      for (auto& th : pool)
        th.join();
    };
    core_.UpdateValuesFromCallback(fetch_upper, parallel_for);
    GpuBaUploadBcjValues(st, core_.CsrValues().empty() ? nullptr : core_.CsrValues().data(),
                         core_.BorderFactorV().empty() ? nullptr : core_.BorderFactorV().data());
    if (has_coarse_)
      coarse_ready_ = GpuBaUpdateCoarseFactor(st);
    else
      coarse_ready_ = false;
  }

  bool Initialized() const { return initialized_; }
  double LastRho() const { return core_.LastRho(); }
  double LastAlpha() const { return core_.LastAlpha(); }
  int GlobalDim() const { return core_.GlobalDim(); }
  int ClusterDim() const { return cluster_dim_; }
  int CoarseDim() const { return coarse_dim_; }
  bool CoarseReady() const { return coarse_ready_; }

 private:
  bool initialized_ = false;
  bool has_coarse_ = false;
  bool coarse_ready_ = false;
  int cluster_dim_ = 96;
  int coarse_dim_ = 0;
  geosun_ceres::BorderedClusterJacobiCore core_;
  std::unordered_map<uint64_t, int> gather_map_;
  std::vector<double> h_gather_buf_;
};

}  // namespace

GpuBaSolverTestReport InspectGpuBaSolversForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius, int pcg_max_iters, double pcg_r_tol,
    int inexact_max_iters, bool test_non_spd) {
  GpuBaSolverTestReport rep;
  const GpuBaPackedProblem packed = PackGpuBaProblem(m, initial, stage, opt);
  GpuBaPriorSubproblem prior(packed, m, initial, stage, opt);

  std::vector<int> f_pos(packed.f_blocks.size()), f_size(packed.f_blocks.size());
  for (size_t i = 0; i < packed.f_blocks.size(); ++i) {
    f_pos[i] = packed.f_blocks[i].pos;
    f_size[i] = packed.f_blocks[i].size;
  }
  std::vector<int> pr_rb, pr_cb;
  for (const auto& [rb, cb] : prior.BlockPairs()) {
    pr_rb.push_back(rb);
    pr_cb.push_back(cb);
  }

  GpuBaCudaInitDesc desc{};
  desc.shutter = packed.shutter;
  desc.num_tracks = int(packed.tracks.size());
  for (int i = 0; i < 3; ++i) {
    desc.bucket_offsets[i] = packed.bucket_offsets[i];
    desc.bucket_counts[i] = packed.bucket_counts[i];
  }
  desc.bucket2_obs_total = packed.bucket2_obs_total;
  desc.bucket2_scratch_offsets =
      packed.bucket2_scratch_offsets.empty() ? nullptr : packed.bucket2_scratch_offsets.data();
  desc.tracks = packed.tracks.data();
  desc.obs = packed.obs.data();
  desc.num_obs = int(packed.obs.size());
  desc.planes = packed.planes.empty() ? nullptr : packed.planes.data();
  desc.num_planes = int(packed.planes.size());
  desc.images = packed.images.data();
  desc.num_images = int(packed.images.size());
  desc.cameras[0] = packed.cameras[0];
  desc.cameras[1] = packed.cameras[1];
  desc.f_blk_pos = f_pos.data();
  desc.f_blk_size = f_size.data();
  desc.num_f_blocks = int(packed.f_blocks.size());
  desc.total_f_tangent_dim = packed.total_f_tangent_dim;
  desc.init_points = packed.init_points.data();
  desc.init_img_params = packed.init_img_params.data();
  desc.init_cam_params = packed.init_cam_params.data();
  desc.prior_pairs_rb = pr_rb.empty() ? nullptr : pr_rb.data();
  desc.prior_pairs_cb = pr_cb.empty() ? nullptr : pr_cb.data();
  desc.num_prior_pairs = int(pr_rb.size());
  desc.plane_gate_over_sigma = PlaneGate / PlaneBaseSigma;

  UniqueGpuBaCudaState st(GpuBaCreateState());
  int num_upper = 0;
  int64_t s_nnz = 0;
  if (!GpuBaInitStaticAndBuildUpperCsr(st.get(), desc, &num_upper, &s_nnz))
    return rep;

  std::vector<int> row_ptr(packed.f_blocks.size() + 1, 0);
  std::vector<int> col_blk(static_cast<size_t>(num_upper), 0);
  std::vector<int64_t> val_offset(static_cast<size_t>(num_upper), 0);
  GpuBaCopyUpperCsrMetaToHost(st.get(), row_ptr.data(), col_blk.data(), val_offset.data());

  const int N = packed.total_f_tangent_dim;
  const int n_tracks = int(packed.tracks.size());
  std::vector<double> ones(static_cast<size_t>(N), 1.0);
  double prior_cost0 = 0.0;
  std::vector<double> prior_grad0, prior_diag0;
  GpuBaPriorHessianBlocks prior_blocks0;
  if (!prior.EvaluateLinearized(ones, &prior_cost0, &prior_grad0, &prior_diag0, &prior_blocks0))
    return rep;
  double obs_cost0 = 0.0;
  std::vector<double> s_f(static_cast<size_t>(N), 1.0);
  if (!GpuBaEvalCostGradDiag(st.get(), prior_diag0.data(), true, &obs_cost0, nullptr, nullptr,
                             s_f.data()))
    return rep;

  double prior_cost = 0.0;
  std::vector<double> prior_grad, prior_diag;
  GpuBaPriorHessianBlocks prior_blocks;
  if (!prior.EvaluateLinearized(s_f, &prior_cost, &prior_grad, &prior_diag, &prior_blocks))
    return rep;
  const PriorScatterPlan plan = BuildPriorScatterPlan(prior_blocks, row_ptr, col_blk, val_offset);
  double obs_cost = 0.0;
  if (!GpuBaLinearizeAndEliminate(
          st.get(), radius, false, plan.s_offsets.empty() ? nullptr : plan.s_offsets.data(),
          plan.r_sizes.empty() ? nullptr : plan.r_sizes.data(),
          plan.c_sizes.empty() ? nullptr : plan.c_sizes.data(),
          plan.val_offsets.empty() ? nullptr : plan.val_offsets.data(),
          int(prior_blocks.blocks.size()),
          prior_blocks.values.empty() ? nullptr : prior_blocks.values.data(),
          int(prior_blocks.values.size()), prior_grad.data(), prior_diag.data(), &obs_cost))
    return rep;

  // Download S, g_z, g_red for reference checks.
  std::vector<double> h_s_vals(static_cast<size_t>(s_nnz), 0.0);
  rep.g_z = Eigen::VectorXd::Zero(N);
  rep.g_red = Eigen::VectorXd::Zero(N);
  Eigen::VectorXd diag_tmp = Eigen::VectorXd::Zero(N);
  GpuBaDownloadDebugState(st.get(), h_s_vals.data(), rep.g_z.data(), rep.g_red.data(),
                          diag_tmp.data());
  rep.S = Eigen::MatrixXd::Zero(N, N);
  for (int rb = 0; rb < int(packed.f_blocks.size()); ++rb) {
    const int r0 = f_pos[size_t(rb)];
    const int rsz = f_size[size_t(rb)];
    for (int k = row_ptr[size_t(rb)]; k < row_ptr[size_t(rb + 1)]; ++k) {
      const int cb = col_blk[size_t(k)];
      const int c0 = f_pos[size_t(cb)];
      const int csz = f_size[size_t(cb)];
      const double* blk = h_s_vals.data() + val_offset[size_t(k)];
      for (int r = 0; r < rsz; ++r) {
        for (int c = 0; c < csz; ++c) {
          const double v = blk[r * csz + c];
          rep.S(r0 + r, c0 + c) = v;
          if (rb != cb)
            rep.S(c0 + c, r0 + r) = v;
        }
      }
    }
  }

  // 1. Test SymmetricBlockCsrSpMv on deterministic pseudo-random vector x.
  std::mt19937 rng(20261225);
  std::uniform_real_distribution<double> u(-1.5, 1.5);
  rep.spmv_x = Eigen::VectorXd(N);
  for (int i = 0; i < N; ++i)
    rep.spmv_x[i] = u(rng);
  rep.spmv_y = Eigen::VectorXd::Zero(N);
  GpuBaSymmetricBlockCsrSpMvHost(st.get(), rep.spmv_x.data(), rep.spmv_y.data());

  // 2. Test Path 1: GPU FP64 Dense Cholesky + BackSubstitute.
  const GpuBaLinearResult dense_res = GpuBaSolveDenseCholeskyFp64(st.get());
  rep.dense_status = dense_res.status;
  rep.dz_dense = Eigen::VectorXd::Zero(N);
  rep.dy_dense = Eigen::VectorXd::Zero(n_tracks * 3);
  if (dense_res.status == GpuBaLinearStatus::Success) {
    if (!GpuBaBackSubstituteAndModelCostChange(st.get(), radius, &rep.dm_dense))
      return rep;
    GpuBaDownloadLinearStep(st.get(), rep.dz_dense.data(), nullptr, rep.dy_dense.data());
  }

  // 3. Test Path 2: CPU BCJ + GPU Symmetric Block-CSR PCG (converged + forced 3-iter inexact).
  const int ba_threads = std::clamp(ResolveBaWorkers(opt.workers, ActiveHardwareProfile()), 1,
                                    std::max(1, ActiveHardwareProfile().logical_cores));
  const std::vector<int> f_blk_is_pose_img = BuildPoseImageBlockFlags(packed);
  GpuBaBcjBridge bcj;
  bcj.InitStructure(st.get(), f_size, f_pos, f_blk_is_pose_img, row_ptr, col_blk, val_offset);
  bcj.UpdateNumeric(st.get(), ba_threads);

  const GpuBaLinearResult pcg_res =
      GpuBaSolveBcjPcgFp64(st.get(), pcg_max_iters, /*q_tolerance=*/0.0, pcg_r_tol);
  rep.pcg_status = pcg_res.status;
  rep.pcg_iters = pcg_res.iterations;
  rep.dz_pcg = Eigen::VectorXd::Zero(N);
  rep.s_dz_pcg = Eigen::VectorXd::Zero(N);
  GpuBaDownloadLinearStep(st.get(), rep.dz_pcg.data(), rep.s_dz_pcg.data(), nullptr);

  const GpuBaLinearResult inexact_res =
      GpuBaSolveBcjPcgFp64(st.get(), inexact_max_iters, /*q_tolerance=*/0.0, 1e-15);
  rep.pcg_inexact_status = inexact_res.status;
  rep.pcg_inexact_iters = inexact_res.iterations;
  rep.dz_inexact = Eigen::VectorXd::Zero(N);
  rep.s_dz_inexact = Eigen::VectorXd::Zero(N);
  rep.dy_inexact = Eigen::VectorXd::Zero(n_tracks * 3);
  if (inexact_res.status != GpuBaLinearStatus::NumericalFailure) {
    if (!GpuBaBackSubstituteAndModelCostChange(st.get(), radius, &rep.dm_inexact))
      return rep;
    GpuBaDownloadLinearStep(st.get(), rep.dz_inexact.data(), rep.s_dz_inexact.data(),
                            rep.dy_inexact.data());
  }

  // 4. Optional non-SPD Dense Cholesky test.
  if (test_non_spd) {
    const double big_neg = -(std::abs(rep.S(0, 0)) + 1.0) * 1e4;
    GpuBaPerturbFirstDiagForTest(st.get(), big_neg);
    rep.non_spd_dense_status = GpuBaSolveDenseCholeskyFp64(st.get()).status;
  }

  rep.ok = true;
  return rep;
}

CeresBackSubReference ComputeCeresBackSubReferenceForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius, const Eigen::VectorXd& dz_scaled) {
  using namespace optimization_detail;
  CeresBackSubReference out;
  const GpuBaPackedProblem packed = PackGpuBaProblem(m, initial, stage, opt);

  ceres::CauchyLoss plane_loss(PlaneGate / PlaneBaseSigma);
  CameraPriorLossPool loss_pool;
  ceres::Problem problem;
  auto* huber_loss = new ceres::HuberLoss(2.0);

  std::vector<Eigen::Vector3d> pts(m.points.size());
  for (size_t i = 0; i < m.points.size(); ++i)
    pts[i] = m.points[i].xyz;
  std::vector<std::array<double, 13>> sh_imgs(m.images.size());
  std::array<std::array<double, 9>, 2> sh_cams{};
  std::vector<std::array<double, 7>> std_imgs(m.images.size());
  std::array<std::array<double, 8>, 2> std_cams{};
  for (size_t di = 0; di < packed.images.size(); ++di) {
    const uint32_t oid = packed.images[di].orig_image_id;
    if (packed.shutter)
      std::copy_n(packed.init_img_params.data() + di * 13, 13, sh_imgs[oid].data());
    else
      std::copy_n(packed.init_img_params.data() + di * 7, 7, std_imgs[oid].data());
  }
  for (size_t cid = 0; cid < 2; ++cid) {
    if (packed.shutter)
      std::copy_n(packed.init_cam_params.data() + cid * 9, 9, sh_cams[cid].data());
    else
      std::copy_n(packed.init_cam_params.data() + cid * 8, 8, std_cams[cid].data());
  }
  auto img_ptr = [&](uint32_t oid) -> double* {
    return packed.shutter ? sh_imgs[oid].data() : std_imgs[oid].data();
  };
  auto cam_ptr = [&](uint32_t cid) -> double* {
    return packed.shutter ? sh_cams[cid].data() : std_cams[cid].data();
  };

  std::vector<double*> var_pt_ptrs;
  std::vector<int> var_pt_track_ids;
  for (size_t ti = 0; ti < packed.tracks.size(); ++ti) {
    const auto& tr = packed.tracks[ti];
    double* p_ptr = pts[tr.orig_point_id].data();
    for (int k = 0; k < tr.obs_count; ++k) {
      const auto& o = packed.obs[size_t(tr.obs_begin + k)];
      const uint32_t oid = packed.images[size_t(o.img_idx)].orig_image_id;
      const uint32_t cid = packed.images[size_t(o.img_idx)].cam_id;
      const Eigen::Vector2d px(o.px, o.py);
      if (packed.shutter) {
        problem.AddResidualBlock(new ShutterReprojection(px, o.s), huber_loss, img_ptr(oid), p_ptr,
                                 cam_ptr(cid));
        if (o.depth_gain > 0.0)
          problem.AddResidualBlock(new Depth<13>(o.depth_min, o.depth_gain), nullptr, img_ptr(oid),
                                   p_ptr);
      } else {
        problem.AddResidualBlock(new Reprojection(px), huber_loss, img_ptr(oid), p_ptr,
                                 cam_ptr(cid));
        if (o.depth_gain > 0.0)
          problem.AddResidualBlock(new Depth<7>(o.depth_min, o.depth_gain), nullptr, img_ptr(oid),
                                   p_ptr);
      }
    }
    if (tr.is_fixed) {
      problem.SetParameterBlockConstant(p_ptr);
    } else {
      var_pt_ptrs.push_back(p_ptr);
      var_pt_track_ids.push_back(int(ti));
    }
  }
  for (const auto& pl : opt.planes) {
    if (pl.point < pts.size() && problem.HasParameterBlock(pts[pl.point].data()) &&
        pl.sigma > 0.0) {
      const double sc = PlaneBaseSigma / pl.sigma;
      problem.AddResidualBlock(
          new PlaneCost(pl.center, pl.normal, PlaneBaseSigma),
          new ceres::ScaledLoss(&plane_loss, sc * sc, ceres::DO_NOT_TAKE_OWNERSHIP),
          pts[pl.point].data());
    }
  }
  for (const auto& img : packed.images) {
    double* block = img_ptr(img.orig_image_id);
    if (!problem.HasParameterBlock(block))
      problem.AddParameterBlock(block, packed.shutter ? 13 : 7);
    if (packed.shutter) {
      if (img.tangent_dim == 0)
        problem.SetParameterBlockConstant(block);
      else if (!img.pose_var) {
        if (img.v_var)
          problem.SetManifold(block, new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6}));
        else
          problem.SetManifold(block,
                              new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6, 10, 11, 12}));
      } else if (img.v_var) {
        problem.SetManifold(
            block, new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                              ceres::EuclideanManifold<9>>());
      } else {
        problem.SetManifold(
            block,
            new ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::SubsetManifold>(
                ceres::EigenQuaternionManifold(), ceres::SubsetManifold(9, {6, 7, 8})));
      }
    } else {
      problem.SetManifold(
          block,
          new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                     ceres::EuclideanManifold<3>>());
      if (img.tangent_dim == 0)
        problem.SetParameterBlockConstant(block);
    }
  }
  for (const uint32_t cid : packed.used_cameras) {
    double* block = cam_ptr(cid);
    const int dim = packed.shutter ? 9 : 8;
    if (!problem.HasParameterBlock(block))
      problem.AddParameterBlock(block, dim);
    if (packed.fixed_rig_and_readout)
      problem.SetParameterBlockConstant(block);
    else if (stage == "fixed") {
      if (packed.shutter)
        problem.SetManifold(block, new ceres::SubsetManifold(9, {0, 1, 2, 3, 4, 5, 6, 7}));
      else
        problem.SetParameterBlockConstant(block);
    } else {
      std::vector<int> fixed;
      if (stage == "focal")
        fixed = {2, 3, 6, 7};
      else if (stage == "radial")
        fixed = {2, 3};
      if (!fixed.empty())
        problem.SetManifold(block, new ceres::SubsetManifold(dim, fixed));
    }
  }
  Pose rig = packed.initial_rig;
  AddCameraPriorsToCeresProblem(problem, nullptr, loss_pool, m, opt, packed.used_images,
                                packed.used_cameras, packed.image_obs_counts, packed.metric,
                                packed.prob_velocity_requested, img_ptr, cam_ptr, rig);

  ceres::Problem::EvaluateOptions eopts;
  eopts.apply_loss_function = true;
  eopts.num_threads = 1;
  eopts.parameter_blocks = var_pt_ptrs;
  for (const auto& fb : packed.f_blocks) {
    if (fb.kind == GpuBaFBlockInfo::Image)
      eopts.parameter_blocks.push_back(img_ptr(packed.images[size_t(fb.local_idx)].orig_image_id));
    else if (fb.kind == GpuBaFBlockInfo::Camera)
      eopts.parameter_blocks.push_back(cam_ptr(uint32_t(fb.local_idx)));
    else
      eopts.parameter_blocks.push_back(rig.params.data());
  }

  double cost = 0.0;
  std::vector<double> residuals, grad;
  ceres::CRSMatrix jac_crs;
  if (!problem.Evaluate(eopts, &cost, &residuals, &grad, &jac_crs))
    return out;

  const int n_y = int(var_pt_ptrs.size()) * 3;
  const int n_f = packed.total_f_tangent_dim;
  const int n_tot = n_y + n_f;

  Eigen::VectorXd diag0 = Eigen::VectorXd::Zero(n_tot);
  for (int r = 0; r < jac_crs.num_rows; ++r) {
    for (int k = jac_crs.rows[size_t(r)]; k < jac_crs.rows[size_t(r + 1)]; ++k) {
      const double v = jac_crs.values[size_t(k)];
      diag0[jac_crs.cols[size_t(k)]] += v * v;
    }
  }
  Eigen::VectorXd s(n_tot);
  for (int i = 0; i < n_tot; ++i)
    s[i] = 1.0 / (1.0 + std::sqrt(std::max(0.0, diag0[i])));

  // Accumulate H_yy (3x3 per var point), g_y, and E^T F dz directly from sparse CRSMatrix.
  std::vector<Eigen::Matrix3d> H_yy(var_pt_ptrs.size(), Eigen::Matrix3d::Zero());
  Eigen::VectorXd g_y = Eigen::VectorXd::Zero(n_y);
  Eigen::VectorXd etf_dz = Eigen::VectorXd::Zero(n_y);
  for (int i = 0; i < n_y; ++i)
    g_y[i] = grad[size_t(i)] * s[i];

  for (int r = 0; r < jac_crs.num_rows; ++r) {
    const int beg = jac_crs.rows[size_t(r)];
    const int end = jac_crs.rows[size_t(r + 1)];
    double f_dz_r = 0.0;
    for (int k = beg; k < end; ++k) {
      const int c = jac_crs.cols[size_t(k)];
      if (c >= n_y)
        f_dz_r += (jac_crs.values[size_t(k)] * s[c]) * dz_scaled[c - n_y];
    }
    for (int i = beg; i < end; ++i) {
      const int ci = jac_crs.cols[size_t(i)];
      if (ci >= n_y)
        continue;
      const double vi = jac_crs.values[size_t(i)] * s[ci];
      etf_dz[ci] += vi * f_dz_r;
      const int p = ci / 3;
      const int li = ci % 3;
      for (int j = beg; j < end; ++j) {
        const int cj = jac_crs.cols[size_t(j)];
        if (cj < n_y && cj / 3 == p)
          H_yy[size_t(p)](li, cj % 3) += vi * (jac_crs.values[size_t(j)] * s[cj]);
      }
    }
  }

  Eigen::VectorXd dy_var = Eigen::VectorXd::Zero(n_y);
  out.dy = Eigen::VectorXd::Zero(int(packed.tracks.size()) * 3);
  for (size_t p = 0; p < var_pt_ptrs.size(); ++p) {
    Eigen::Matrix3d E = H_yy[p];
    for (int a = 0; a < 3; ++a)
      E(a, a) += std::clamp(E(a, a), 1e-6, 1e32) / radius;
    const Eigen::Vector3d dyp = -E.llt().solve(g_y.segment<3>(int(p) * 3) +
                                               etf_dz.segment<3>(int(p) * 3));
    dy_var.segment<3>(int(p) * 3) = dyp;
    out.dy.segment<3>(var_pt_track_ids[p] * 3) = dyp;
  }

  // Exact Ceres model_cost_change = -(J_s * dx)^T * (r_corr + 0.5 * J_s * dx)
  Eigen::VectorXd dx(n_tot);
  dx.head(n_y) = dy_var;
  dx.tail(n_f) = dz_scaled;
  double dm = 0.0;
  for (int r = 0; r < jac_crs.num_rows; ++r) {
    double jdx = 0.0;
    for (int k = jac_crs.rows[size_t(r)]; k < jac_crs.rows[size_t(r + 1)]; ++k) {
      const int c = jac_crs.cols[size_t(k)];
      jdx += (jac_crs.values[size_t(k)] * s[c]) * dx[c];
    }
    dm -= jdx * (residuals[size_t(r)] + 0.5 * jdx);
  }
  out.model_cost_change = dm;
  out.ok = true;
  return out;
}

GpuBaPcgBreakdownReport InspectGpuBaPcgBreakdownForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius) {
  GpuBaPcgBreakdownReport rep;
  const GpuBaPackedProblem packed = PackGpuBaProblem(m, initial, stage, opt);
  GpuBaPriorSubproblem prior(packed, m, initial, stage, opt);

  std::vector<int> f_pos(packed.f_blocks.size()), f_size(packed.f_blocks.size());
  for (size_t i = 0; i < packed.f_blocks.size(); ++i) {
    f_pos[i] = packed.f_blocks[i].pos;
    f_size[i] = packed.f_blocks[i].size;
  }
  std::vector<int> pr_rb, pr_cb;
  for (const auto& [rb, cb] : prior.BlockPairs()) {
    pr_rb.push_back(rb);
    pr_cb.push_back(cb);
  }

  GpuBaCudaInitDesc desc{};
  desc.shutter = packed.shutter;
  desc.num_tracks = int(packed.tracks.size());
  for (int i = 0; i < 3; ++i) {
    desc.bucket_offsets[i] = packed.bucket_offsets[i];
    desc.bucket_counts[i] = packed.bucket_counts[i];
  }
  desc.bucket2_obs_total = packed.bucket2_obs_total;
  desc.bucket2_scratch_offsets =
      packed.bucket2_scratch_offsets.empty() ? nullptr : packed.bucket2_scratch_offsets.data();
  desc.tracks = packed.tracks.data();
  desc.obs = packed.obs.data();
  desc.num_obs = int(packed.obs.size());
  desc.planes = packed.planes.empty() ? nullptr : packed.planes.data();
  desc.num_planes = int(packed.planes.size());
  desc.images = packed.images.data();
  desc.num_images = int(packed.images.size());
  desc.cameras[0] = packed.cameras[0];
  desc.cameras[1] = packed.cameras[1];
  desc.f_blk_pos = f_pos.data();
  desc.f_blk_size = f_size.data();
  desc.num_f_blocks = int(packed.f_blocks.size());
  desc.total_f_tangent_dim = packed.total_f_tangent_dim;
  desc.init_points = packed.init_points.data();
  desc.init_img_params = packed.init_img_params.data();
  desc.init_cam_params = packed.init_cam_params.data();
  desc.prior_pairs_rb = pr_rb.empty() ? nullptr : pr_rb.data();
  desc.prior_pairs_cb = pr_cb.empty() ? nullptr : pr_cb.data();
  desc.num_prior_pairs = int(pr_rb.size());
  desc.plane_gate_over_sigma = PlaneGate / PlaneBaseSigma;

  UniqueGpuBaCudaState st(GpuBaCreateState());
  int num_upper = 0;
  int64_t s_nnz = 0;
  if (!GpuBaInitStaticAndBuildUpperCsr(st.get(), desc, &num_upper, &s_nnz))
    return rep;

  std::vector<int> row_ptr(packed.f_blocks.size() + 1, 0);
  std::vector<int> col_blk(static_cast<size_t>(num_upper), 0);
  std::vector<int64_t> val_offset(static_cast<size_t>(num_upper), 0);
  GpuBaCopyUpperCsrMetaToHost(st.get(), row_ptr.data(), col_blk.data(), val_offset.data());

  const int N = packed.total_f_tangent_dim;
  std::vector<double> ones(static_cast<size_t>(N), 1.0);
  double prior_cost0 = 0.0;
  std::vector<double> prior_grad0, prior_diag0;
  GpuBaPriorHessianBlocks prior_blocks0;
  if (!prior.EvaluateLinearized(ones, &prior_cost0, &prior_grad0, &prior_diag0, &prior_blocks0))
    return rep;
  double obs_cost0 = 0.0;
  std::vector<double> s_f(static_cast<size_t>(N), 1.0);
  if (!GpuBaEvalCostGradDiag(st.get(), prior_diag0.data(), true, &obs_cost0, nullptr, nullptr,
                             s_f.data()))
    return rep;

  double prior_cost = 0.0;
  std::vector<double> prior_grad, prior_diag;
  GpuBaPriorHessianBlocks prior_blocks;
  if (!prior.EvaluateLinearized(s_f, &prior_cost, &prior_grad, &prior_diag, &prior_blocks))
    return rep;
  const PriorScatterPlan plan = BuildPriorScatterPlan(prior_blocks, row_ptr, col_blk, val_offset);
  double obs_cost = 0.0;
  if (!GpuBaLinearizeAndEliminate(
          st.get(), radius, false, plan.s_offsets.empty() ? nullptr : plan.s_offsets.data(),
          plan.r_sizes.empty() ? nullptr : plan.r_sizes.data(),
          plan.c_sizes.empty() ? nullptr : plan.c_sizes.data(),
          plan.val_offsets.empty() ? nullptr : plan.val_offsets.data(),
          int(prior_blocks.blocks.size()),
          prior_blocks.values.empty() ? nullptr : prior_blocks.values.data(),
          int(prior_blocks.values.size()), prior_grad.data(), prior_diag.data(), &obs_cost))
    return rep;

  const int ba_threads = std::clamp(ResolveBaWorkers(opt.workers, ActiveHardwareProfile()), 1,
                                    std::max(1, ActiveHardwareProfile().logical_cores));
  const std::vector<int> f_blk_is_pose_img = BuildPoseImageBlockFlags(packed);
  GpuBaBcjBridge bcj;
  bcj.InitStructure(st.get(), f_size, f_pos, f_blk_is_pose_img, row_ptr, col_blk, val_offset);
  bcj.UpdateNumeric(st.get(), ba_threads);

  // Reference solution frozen at iter 10 (with tight r_tol so PCG does not exit before iter 11).
  (void)GpuBaSolveBcjPcgFp64(st.get(), 10, 0.0, 1e-12);
  rep.dz_ref_iter10 = Eigen::VectorXd::Zero(N);
  GpuBaDownloadLinearStep(st.get(), rep.dz_ref_iter10.data(), nullptr, nullptr);

  // Fault A: pq == 0 at iter 11 (mid-stride [9..16], crosses iter-16 cublasDaxpy residual reset).
  const auto r_pq = GpuBaSolveBcjPcgWithBreakdownForTest(
      st.get(), 40, 0.0, 1e-12, 11, GpuBaPcgFaultKind::PqZero, &rep.pq_zero_host_mode_restored);
  rep.pq_zero_status = r_pq.status;
  rep.pq_zero_iters = r_pq.iterations;
  rep.dz_pq_zero = Eigen::VectorXd::Zero(N);
  rep.s_dz_pq_zero = Eigen::VectorXd::Zero(N);
  GpuBaDownloadLinearStep(st.get(), rep.dz_pq_zero.data(), rep.s_dz_pq_zero.data(), nullptr);

  // Fault B: rho < 0 at iter 11.
  const auto r_rn = GpuBaSolveBcjPcgWithBreakdownForTest(
      st.get(), 40, 0.0, 1e-12, 11, GpuBaPcgFaultKind::RhoNegative,
      &rep.rho_neg_host_mode_restored);
  rep.rho_neg_status = r_rn.status;
  rep.rho_neg_iters = r_rn.iterations;
  rep.dz_rho_neg = Eigen::VectorXd::Zero(N);
  GpuBaDownloadLinearStep(st.get(), rep.dz_rho_neg.data(), nullptr, nullptr);

  // Fault C: rho == NaN at iter 11.
  const auto r_nn = GpuBaSolveBcjPcgWithBreakdownForTest(
      st.get(), 40, 0.0, 1e-12, 11, GpuBaPcgFaultKind::RhoNaN, &rep.rho_nan_host_mode_restored);
  rep.rho_nan_status = r_nn.status;
  rep.rho_nan_iters = r_nn.iterations;
  rep.dz_rho_nan = Eigen::VectorXd::Zero(N);
  GpuBaDownloadLinearStep(st.get(), rep.dz_rho_nan.data(), nullptr, nullptr);

  // Fault D: rho == NaN at iter 1 (exercises p = z branch).
  const auto r_f1 = GpuBaSolveBcjPcgWithBreakdownForTest(
      st.get(), 16, 0.0, 1e-12, 1, GpuBaPcgFaultKind::RhoNaN,
      &rep.first_iter_nan_host_mode_restored);
  rep.first_iter_nan_status = r_f1.status;
  rep.first_iter_nan_iters = r_f1.iterations;
  rep.dz_first_iter_nan = Eigen::VectorXd::Zero(N);
  GpuBaDownloadLinearStep(st.get(), rep.dz_first_iter_nan.data(), nullptr, nullptr);

  rep.ok = true;
  return rep;
}

namespace {

inline void EigenQuatPlusHost(const double q_in[4], const double dq[3], double q_out[4]) {
  const double th = std::sqrt(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]);
  double sinc, c;
  if (th < 1e-8) {
    const double t2 = th * th;
    sinc = 1.0 - t2 / 6.0;
    c = 1.0 - 0.5 * t2;
  } else {
    sinc = std::sin(th) / th;
    c = std::cos(th);
  }
  // q_delta = [sinc*dq, c] in Eigen [x, y, z, w] order, left-multiplied: q_out = q_delta * q_in
  const Eigen::Quaterniond q_delta(c, sinc * dq[0], sinc * dq[1], sinc * dq[2]);
  const Eigen::Quaterniond q_cur(q_in[3], q_in[0], q_in[1], q_in[2]);
  const Eigen::Quaterniond q_new = (q_delta * q_cur).normalized();
  q_out[0] = q_new.x();
  q_out[1] = q_new.y();
  q_out[2] = q_new.z();
  q_out[3] = q_new.w();
}

void ProjectInitialBoundsHost(const GpuBaPackedProblem& packed, std::vector<double>& img_params,
                              std::array<double, 18>& cam_params) {
  if (!packed.is_constrained)
    return;
  for (size_t i = 0; i < img_params.size(); ++i)
    img_params[i] = std::clamp(img_params[i], packed.img_lb[i], packed.img_ub[i]);
  const int cam_len = packed.shutter ? 18 : 16;
  for (int i = 0; i < cam_len; ++i)
    cam_params[size_t(i)] = std::clamp(cam_params[size_t(i)], packed.cam_lb[size_t(i)],
                                       packed.cam_ub[size_t(i)]);
}

void PlusAndProjectHost(const GpuBaPackedProblem& packed, const std::vector<double>& cur_img,
                        const std::array<double, 18>& cur_cam, const Pose& cur_rig,
                        const std::vector<double>& delta_z, double alpha,
                        std::vector<double>* cand_img, std::array<double, 18>* cand_cam,
                        Pose* cand_rig) {
  *cand_img = cur_img;
  *cand_cam = cur_cam;
  *cand_rig = cur_rig;

  const int img_stride = packed.shutter ? 13 : 7;
  for (size_t di = 0; di < packed.images.size(); ++di) {
    const auto& img = packed.images[di];
    if (img.f_blk < 0 || img.tangent_dim <= 0)
      continue;
    const double* src = cur_img.data() + di * size_t(img_stride);
    double* dst = cand_img->data() + di * size_t(img_stride);
    const double* lb = packed.img_lb.data() + di * size_t(img_stride);
    const double* ub = packed.img_ub.data() + di * size_t(img_stride);
    const double* d = delta_z.data() + img.tangent_pos;
    int k = 0;
    if (img.pose_var) {
      const double dq[3] = {alpha * d[0], alpha * d[1], alpha * d[2]};
      EigenQuatPlusHost(src, dq, dst);
      dst[4] = src[4] + alpha * d[3];
      dst[5] = src[5] + alpha * d[4];
      dst[6] = src[6] + alpha * d[5];
      k += 6;
    }
    if (packed.shutter && img.w_var) {
      for (int a = 0; a < 3; ++a)
        dst[7 + a] = std::clamp(src[7 + a] + alpha * d[k + a], lb[7 + a], ub[7 + a]);
      k += 3;
    }
    if (packed.shutter && img.v_var) {
      for (int a = 0; a < 3; ++a)
        dst[10 + a] = std::clamp(src[10 + a] + alpha * d[k + a], lb[10 + a], ub[10 + a]);
      k += 3;
    }
  }

  const int cam_stride = packed.shutter ? 9 : 8;
  for (int cid = 0; cid < 2; ++cid) {
    const auto& cd = packed.cameras[size_t(cid)];
    if (cd.f_blk < 0 || cd.tangent_dim <= 0)
      continue;
    const double* src = cur_cam.data() + size_t(cid * cam_stride);
    double* dst = cand_cam->data() + size_t(cid * cam_stride);
    const double* lb = packed.cam_lb.data() + size_t(cid * cam_stride);
    const double* ub = packed.cam_ub.data() + size_t(cid * cam_stride);
    const double* d = delta_z.data() + cd.tangent_pos;
    for (int a = 0; a < cam_stride; ++a) {
      const int8_t toff = cd.ambient_to_tangent[a];
      if (toff >= 0)
        dst[a] = std::clamp(src[a] + alpha * d[toff], lb[a], ub[a]);
    }
  }

  if (packed.rig_f_blk >= 0 && packed.rig_tangent_pos >= 0) {
    const double* d = delta_z.data() + packed.rig_tangent_pos;
    const double dq[3] = {alpha * d[0], alpha * d[1], alpha * d[2]};
    EigenQuatPlusHost(cur_rig.params.data(), dq, cand_rig->params.data());
    cand_rig->params[4] = cur_rig.params[4] + alpha * d[3];
    cand_rig->params[5] = cur_rig.params[5] + alpha * d[4];
    cand_rig->params[6] = cur_rig.params[6] + alpha * d[5];
  }
}

double ProjectedGradMaxNormHost(const GpuBaPackedProblem& packed,
                                const std::vector<double>& cur_img,
                                const std::array<double, 18>& cur_cam, const Pose& cur_rig,
                                const std::vector<double>& g_z_unscaled, double pt_grad_inf) {
  double max_n = pt_grad_inf;
  const int img_stride = packed.shutter ? 13 : 7;
  for (size_t di = 0; di < packed.images.size(); ++di) {
    const auto& img = packed.images[di];
    if (img.f_blk < 0 || img.tangent_dim <= 0)
      continue;
    const double* x = cur_img.data() + di * size_t(img_stride);
    const double* lb = packed.img_lb.data() + di * size_t(img_stride);
    const double* ub = packed.img_ub.data() + di * size_t(img_stride);
    const double* g = g_z_unscaled.data() + img.tangent_pos;
    int k = 0;
    if (img.pose_var) {
      const double neg_dq[3] = {-g[0], -g[1], -g[2]};
      double q_step[4];
      EigenQuatPlusHost(x, neg_dq, q_step);
      for (int a = 0; a < 4; ++a)
        max_n = std::max(max_n, std::abs(x[a] - q_step[a]));
      for (int a = 3; a < 6; ++a)
        max_n = std::max(max_n, std::abs(g[a]));
      k += 6;
    }
    if (packed.shutter && img.w_var) {
      for (int a = 0; a < 3; ++a) {
        const double p = std::clamp(x[7 + a] - g[k + a], lb[7 + a], ub[7 + a]);
        max_n = std::max(max_n, std::abs(x[7 + a] - p));
      }
      k += 3;
    }
    if (packed.shutter && img.v_var) {
      for (int a = 0; a < 3; ++a) {
        const double p = std::clamp(x[10 + a] - g[k + a], lb[10 + a], ub[10 + a]);
        max_n = std::max(max_n, std::abs(x[10 + a] - p));
      }
      k += 3;
    }
  }

  const int cam_stride = packed.shutter ? 9 : 8;
  for (int cid = 0; cid < 2; ++cid) {
    const auto& cd = packed.cameras[size_t(cid)];
    if (cd.f_blk < 0 || cd.tangent_dim <= 0)
      continue;
    const double* x = cur_cam.data() + size_t(cid * cam_stride);
    const double* lb = packed.cam_lb.data() + size_t(cid * cam_stride);
    const double* ub = packed.cam_ub.data() + size_t(cid * cam_stride);
    const double* g = g_z_unscaled.data() + cd.tangent_pos;
    for (int a = 0; a < cam_stride; ++a) {
      const int8_t toff = cd.ambient_to_tangent[a];
      if (toff >= 0) {
        const double p = std::clamp(x[a] - g[toff], lb[a], ub[a]);
        max_n = std::max(max_n, std::abs(x[a] - p));
      }
    }
  }

  if (packed.rig_f_blk >= 0 && packed.rig_tangent_pos >= 0) {
    const double* g = g_z_unscaled.data() + packed.rig_tangent_pos;
    const double neg_dq[3] = {-g[0], -g[1], -g[2]};
    double q_step[4];
    EigenQuatPlusHost(cur_rig.params.data(), neg_dq, q_step);
    for (int a = 0; a < 4; ++a)
      max_n = std::max(max_n, std::abs(cur_rig.params[size_t(a)] - q_step[a]));
    for (int a = 3; a < 6; ++a)
      max_n = std::max(max_n, std::abs(g[a]));
  }
  return max_n;
}

}  // namespace

std::optional<Json> TryOptimizeGpuSchur(Reconstruction& m, const std::array<Camera, 2>& initial,
                                        const std::string& stage, const OptimizationOptions& opt,
                                        const GpuBaTestHooks* hooks) {
  const auto started = Clock::now();
  const GpuBaPackedProblem packed = PackGpuBaProblem(m, initial, stage, opt);
  if (!hooks && (!packed.has_variable_points || !opt.variable_images.empty() ||
                 packed.used_images.size() < 64))
    return std::nullopt;
  if (!CanUseGpuBa(packed)) {
    Log("BA GPU fused Schur skipped (upfront VRAM/device guard); falling back to Ceres "
        "ITERATIVE_SCHUR");
    return std::nullopt;
  }

  GpuBaPriorSubproblem prior(packed, m, initial, stage, opt);
  std::vector<int> f_pos(packed.f_blocks.size()), f_size(packed.f_blocks.size());
  for (size_t i = 0; i < packed.f_blocks.size(); ++i) {
    f_pos[i] = packed.f_blocks[i].pos;
    f_size[i] = packed.f_blocks[i].size;
  }
  std::vector<int> pr_rb, pr_cb;
  pr_rb.reserve(prior.BlockPairs().size());
  pr_cb.reserve(prior.BlockPairs().size());
  for (const auto& [rb, cb] : prior.BlockPairs()) {
    pr_rb.push_back(rb);
    pr_cb.push_back(cb);
  }

  GpuBaCudaInitDesc desc{};
  desc.shutter = packed.shutter;
  desc.num_tracks = int(packed.tracks.size());
  for (int i = 0; i < 3; ++i) {
    desc.bucket_offsets[i] = packed.bucket_offsets[i];
    desc.bucket_counts[i] = packed.bucket_counts[i];
  }
  desc.bucket2_obs_total = packed.bucket2_obs_total;
  desc.bucket2_scratch_offsets =
      packed.bucket2_scratch_offsets.empty() ? nullptr : packed.bucket2_scratch_offsets.data();
  desc.tracks = packed.tracks.data();
  desc.obs = packed.obs.data();
  desc.num_obs = int(packed.obs.size());
  desc.planes = packed.planes.empty() ? nullptr : packed.planes.data();
  desc.num_planes = int(packed.planes.size());
  desc.images = packed.images.data();
  desc.num_images = int(packed.images.size());
  desc.cameras[0] = packed.cameras[0];
  desc.cameras[1] = packed.cameras[1];
  desc.f_blk_pos = f_pos.data();
  desc.f_blk_size = f_size.data();
  desc.num_f_blocks = int(packed.f_blocks.size());
  desc.total_f_tangent_dim = packed.total_f_tangent_dim;
  desc.init_points = packed.init_points.data();
  desc.init_img_params = packed.init_img_params.data();
  desc.init_cam_params = packed.init_cam_params.data();
  desc.prior_pairs_rb = pr_rb.empty() ? nullptr : pr_rb.data();
  desc.prior_pairs_cb = pr_cb.empty() ? nullptr : pr_cb.data();
  desc.num_prior_pairs = int(pr_rb.size());
  desc.plane_gate_over_sigma = PlaneGate / PlaneBaseSigma;

  UniqueGpuBaCudaState st(GpuBaCreateState());
  int num_upper = 0;
  int64_t s_nnz = 0;
  if (!GpuBaInitStaticAndBuildUpperCsr(st.get(), desc, &num_upper, &s_nnz)) {
    Log("BA GPU fused Schur skipped (S_upper VRAM guard); falling back to Ceres ITERATIVE_SCHUR");
    return std::nullopt;
  }

  std::vector<int> row_ptr(packed.f_blocks.size() + 1, 0);
  std::vector<int> col_blk(static_cast<size_t>(num_upper), 0);
  std::vector<int64_t> val_offset(static_cast<size_t>(num_upper), 0);
  GpuBaCopyUpperCsrMetaToHost(st.get(), row_ptr.data(), col_blk.data(), val_offset.data());
  const double build_seconds = Seconds(started);
  const double s_upper_mb =
      (double(s_nnz) * double(sizeof(double)) +
       double(num_upper) * double(2 * sizeof(int) + sizeof(int64_t))) /
      (1024.0 * 1024.0);

  const int ba_threads = std::clamp(ResolveBaWorkers(opt.workers, ActiveHardwareProfile()), 1,
                                    std::max(1, ActiveHardwareProfile().logical_cores));
  const int N = packed.total_f_tangent_dim;
  constexpr int kGpuDenseSchurMaxCols = 6000;
  const int dense_max_cols =
      (hooks && hooks->force_dense_max_cols >= 0) ? hooks->force_dense_max_cols
                                                  : kGpuDenseSchurMaxCols;
  bool use_dense = false;
  if (N <= dense_max_cols) {
    DeviceMemoryInfo mem;
    const size_t dense_bytes = size_t(N) * size_t(N) * sizeof(double) + (size_t(512) << 20);
    if (TryQueryDeviceMemory(mem) && mem.free_bytes >= dense_bytes)
      use_dense = true;
  }

  const double fn_tol =
      opt.function_tolerance > 0.0
          ? opt.function_tolerance
          : (opt.iterations <= 100 && opt.planes.empty() && !packed.prob_velocity_requested ? 1e-5
                                                                                            : 1e-6);
  const int max_cg_iters =
      (hooks && hooks->override_max_cg_iters > 0)
          ? hooks->override_max_cg_iters
          : std::clamp(int(packed.used_images.size() / 2), 1000, 1500);
  constexpr double kInitialRadius = 1e4;
  constexpr double kMaxRadius = 1e16;
  constexpr double kQNormTolerance = 0.1;
  constexpr double kMinRadius = 1e-32;
  constexpr double kMinRelativeDecrease = 1e-3;
  constexpr double kGradientTolerance = 1e-10;
  constexpr int kMaxConsecutiveInvalid = 5;
  const bool dynamic_forcing = !(hooks && hooks->disable_dynamic_forcing);
  const std::vector<int> f_blk_is_pose_img = BuildPoseImageBlockFlags(packed);

  Log("BA " + stage + ": " + std::to_string(packed.used_images.size()) + " images, " +
      std::to_string(packed.observations) + " observations (" +
      std::string(use_dense ? "GPU_DENSE_SCHUR" : "GPU_ITERATIVE_SCHUR") + ", N=" +
      std::to_string(N) + ", S_upper=" + std::to_string(int(s_upper_mb)) + " MB)");

  GpuBaBcjBridge bcj;
  std::vector<double> cur_img, cand_img;
  std::array<double, 18> cur_cam{}, cand_cam{};
  Pose cur_rig, cand_rig;

  struct PassResult {
    bool usable = false;
    bool converged = false;
    std::string termination = "FAILURE";
    std::string message;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    int successful_steps = 0;
    int unsuccessful_steps = 0;
    int residual_evals = 0;
    int jacobian_evals = 0;
    int linear_solves = 0;
    int linear_iterations = 0;
    int max_linear_iterations = 0;
    int linear_limit_hits = 0;
    double gpu_elim_seconds = 0.0;
    double bcj_update_seconds = 0.0;
    double gpu_cg_seconds = 0.0;
    double prior_seconds = 0.0;
    double backsub_seconds = 0.0;
    double residual_seconds = 0.0;
    double dense_solve_seconds = 0.0;
    double bcj_rho = 0.0;
    double bcj_alpha = 1.0;
    int bcj_global_dim = 0;
    int coarse_dim = 0;
    bool coarse_ready = false;
    Json iteration_profile = Json::array();
  };

  auto run_pass = [&](bool dense_mode) -> PassResult {
    PassResult pr;
    cur_img = packed.init_img_params;
    cur_cam = packed.init_cam_params;
    cur_rig = packed.initial_rig;
    ProjectInitialBoundsHost(packed, cur_img, cur_cam);
    GpuBaUploadState(st.get(), packed.init_points.data(), cur_img.data(), cur_cam.data());
    prior.SetState(cur_img, cur_cam, cur_rig);

    // Iter 0: unscaled eval + Jacobi scaling
    const auto t_init = Clock::now();
    std::vector<double> ones(static_cast<size_t>(N), 1.0);
    double prior_cost0 = 0.0;
    std::vector<double> prior_grad0, prior_diag0;
    GpuBaPriorHessianBlocks prior_blocks0;
    const auto t_p0 = Clock::now();
    if (!prior.EvaluateLinearized(ones, &prior_cost0, &prior_grad0, &prior_diag0, &prior_blocks0))
      throw std::runtime_error("GPU BA initial prior evaluation failed");
    pr.prior_seconds += Seconds(t_p0);

    double obs_cost0 = 0.0;
    std::vector<double> obs_grad0(static_cast<size_t>(N), 0.0);
    std::vector<double> s_f(static_cast<size_t>(N), 1.0);
    if (!GpuBaEvalCostGradDiag(st.get(), prior_diag0.data(), true, &obs_cost0, obs_grad0.data(),
                               nullptr, s_f.data()))
      throw std::runtime_error("GPU BA initial evaluation failed (invalid depth <= 1e-6)");
    ++pr.residual_evals;

    double x_cost = obs_cost0 + prior_cost0;
    if (!std::isfinite(x_cost))
      throw std::runtime_error("GPU BA initial cost is non-finite");
    pr.initial_cost = x_cost;
    pr.final_cost = x_cost;

    std::vector<double> g_z_unscaled(static_cast<size_t>(N), 0.0);
    for (int i = 0; i < N; ++i)
      g_z_unscaled[size_t(i)] = obs_grad0[size_t(i)] + prior_grad0[size_t(i)];
    double cur_grad_max = ProjectedGradMaxNormHost(
        packed, cur_img, cur_cam, cur_rig, g_z_unscaled,
        GpuBaComputeUnscaledPtGradInf(st.get(), false));

    pr.iteration_profile.push_back({{"iteration", 0},
                                    {"seconds", Seconds(t_init)},
                                    {"step_solver_seconds", 0.0},
                                    {"linear_iterations", 0},
                                    {"cost", x_cost},
                                    {"cost_change", 0.0},
                                    {"gradient_max_norm", cur_grad_max},
                                    {"trust_region_radius", kInitialRadius},
                                    {"valid", true},
                                    {"accepted", true}});
    if (cur_grad_max <= kGradientTolerance) {
      pr.usable = true;
      pr.converged = true;
      pr.termination = "CONVERGENCE";
      pr.message = "Gradient tolerance reached at iteration 0";
      return pr;
    }

    double radius = kInitialRadius;
    double decrease_factor = 2.0;
    double forcing_eta = 0.1;
    bool reuse_diagonal = false;
    int consecutive_invalid = 0;
    auto last_log = Clock::now();

    double cached_prior_cost = 0.0;
    std::vector<double> cached_prior_grad, cached_prior_diag;
    GpuBaPriorHessianBlocks cached_prior_blocks;
    PriorScatterPlan cached_prior_plan;

    std::vector<double> g_z_scaled(static_cast<size_t>(N), 0.0);
    std::vector<double> dz(static_cast<size_t>(N), 0.0);
    std::vector<double> delta_z(static_cast<size_t>(N), 0.0);

    for (int iter = 1; iter <= opt.iterations; ++iter) {
      const auto t_iter = Clock::now();
      // Overlap GPU 3-bucket track elimination with CPU camera-only prior linearization.
      const auto t_el = Clock::now();
      GpuBaLaunchTrackEliminateAsync(st.get(), radius, reuse_diagonal);

      if (!reuse_diagonal) {
        prior.SetState(cur_img, cur_cam, cur_rig);
        const auto t_pr = Clock::now();
        if (!prior.EvaluateLinearized(s_f, &cached_prior_cost, &cached_prior_grad,
                                      &cached_prior_diag, &cached_prior_blocks))
          throw std::runtime_error("GPU BA prior linearization failed");
        cached_prior_plan =
            BuildPriorScatterPlan(cached_prior_blocks, row_ptr, col_blk, val_offset);
        pr.prior_seconds += Seconds(t_pr);
      }

      double obs_cost_lin = 0.0;
      const bool lin_ok = GpuBaFinishEliminateWithPriors(
          st.get(), radius, reuse_diagonal,
          cached_prior_plan.s_offsets.empty() ? nullptr : cached_prior_plan.s_offsets.data(),
          cached_prior_plan.r_sizes.empty() ? nullptr : cached_prior_plan.r_sizes.data(),
          cached_prior_plan.c_sizes.empty() ? nullptr : cached_prior_plan.c_sizes.data(),
          cached_prior_plan.val_offsets.empty() ? nullptr : cached_prior_plan.val_offsets.data(),
          int(cached_prior_blocks.blocks.size()),
          cached_prior_blocks.values.empty() ? nullptr : cached_prior_blocks.values.data(),
          int(cached_prior_blocks.values.size()), cached_prior_grad.data(),
          cached_prior_diag.data(), &obs_cost_lin);
      pr.gpu_elim_seconds += Seconds(t_el);
      ++pr.jacobian_evals;
      if (!lin_ok)
        throw std::runtime_error("GPU BA linearization failed at accepted state");

      if (!reuse_diagonal) {
        GpuBaDownloadScaledGz(st.get(), g_z_scaled.data());
        for (int i = 0; i < N; ++i)
          g_z_unscaled[size_t(i)] = g_z_scaled[size_t(i)] / s_f[size_t(i)];
        cur_grad_max = ProjectedGradMaxNormHost(
            packed, cur_img, cur_cam, cur_rig, g_z_unscaled,
            GpuBaComputeUnscaledPtGradInf(st.get(), true));
        if (cur_grad_max <= kGradientTolerance) {
          pr.usable = true;
          pr.converged = true;
          pr.termination = "CONVERGENCE";
          pr.message = "Gradient tolerance reached";
          pr.final_cost = x_cost;
          return pr;
        }
      }

      // Linear solve on reduced camera system S * dz = -g_red.
      const auto t_step = Clock::now();
      ++pr.linear_solves;
      GpuBaLinearResult lin_res{};
      if (dense_mode) {
        const auto t_d = Clock::now();
        if (hooks && hooks->force_dense_cholesky_failure)
          lin_res = {GpuBaLinearStatus::NumericalFailure, 0};
        else
          lin_res = GpuBaSolveDenseCholeskyFp64(st.get());
        pr.dense_solve_seconds += Seconds(t_d);
      } else {
        const auto t_b = Clock::now();
        if (!bcj.Initialized())
          bcj.InitStructure(st.get(), f_size, f_pos, f_blk_is_pose_img, row_ptr, col_blk,
                            val_offset);
        bcj.UpdateNumeric(st.get(), ba_threads);
        pr.bcj_rho = bcj.LastRho();
        pr.bcj_alpha = bcj.LastAlpha();
        pr.bcj_global_dim = bcj.GlobalDim();
        pr.coarse_dim = bcj.CoarseDim();
        pr.coarse_ready = bcj.CoarseReady();
        pr.bcj_update_seconds += Seconds(t_b);

        const auto t_cg = Clock::now();
        const double q_tol = dynamic_forcing ? kQNormTolerance : 0.0;
        const double r_tol = dynamic_forcing ? forcing_eta : 0.0;
        lin_res = GpuBaSolveBcjPcgFp64(st.get(), max_cg_iters, q_tol, r_tol);
        pr.gpu_cg_seconds += Seconds(t_cg);
      }

      pr.linear_iterations += lin_res.iterations;
      pr.max_linear_iterations = std::max(pr.max_linear_iterations, lin_res.iterations);
      if (!dense_mode && lin_res.iterations >= max_cg_iters)
        ++pr.linear_limit_hits;

      bool step_valid = (lin_res.status != GpuBaLinearStatus::NumericalFailure);
      double model_cost_change = 0.0;
      double pt_g_dot_dy = 0.0;
      if (step_valid) {
        const auto t_bs = Clock::now();
        const bool bs_ok = GpuBaBackSubstituteAndModelCostChange(st.get(), radius,
                                                                 &model_cost_change, &pt_g_dot_dy);
        pr.backsub_seconds += Seconds(t_bs);
        if (!bs_ok || !(model_cost_change > 0.0))
          step_valid = false;
      }
      const double step_solver_seconds = Seconds(t_step);

      if (!step_valid) {
        ++pr.unsuccessful_steps;
        ++consecutive_invalid;
        radius /= decrease_factor;
        decrease_factor *= 2.0;
        forcing_eta = std::max(1e-4, 0.5 * forcing_eta);
        reuse_diagonal = true;
        pr.iteration_profile.push_back({{"iteration", iter},
                                        {"seconds", Seconds(t_iter)},
                                        {"step_solver_seconds", step_solver_seconds},
                                        {"linear_iterations", lin_res.iterations},
                                        {"cost", x_cost},
                                        {"cost_change", 0.0},
                                        {"gradient_max_norm", cur_grad_max},
                                        {"trust_region_radius", radius},
                                        {"valid", false},
                                        {"accepted", false}});
        if (consecutive_invalid >= kMaxConsecutiveInvalid || radius < kMinRadius) {
          pr.usable = (pr.successful_steps > 0 && consecutive_invalid < kMaxConsecutiveInvalid);
          pr.converged = false;
          pr.termination = "FAILURE";
          pr.message = "Max consecutive invalid steps reached (" +
                       std::to_string(consecutive_invalid) + ")";
          pr.final_cost = x_cost;
          return pr;
        }
        continue;
      }
      consecutive_invalid = 0;

      // Undo Jacobi scaling on F-step and evaluate candidate (concurrent GPU obs + CPU prior).
      GpuBaDownloadLinearStep(st.get(), dz.data(), nullptr, nullptr);
      for (int i = 0; i < N; ++i)
        delta_z[size_t(i)] = s_f[size_t(i)] * dz[size_t(i)];

      auto eval_trial = [&](double alpha) -> double {
        const auto t_res = Clock::now();
        PlusAndProjectHost(packed, cur_img, cur_cam, cur_rig, delta_z, alpha, &cand_img, &cand_cam,
                           &cand_rig);
        GpuBaLaunchCandidateCostAsync(st.get(), alpha, cand_img.data(), cand_cam.data());
        prior.SetState(cand_img, cand_cam, cand_rig);
        double prior_cand = 0.0;
        const bool pr_ok = prior.EvaluateCost(&prior_cand);
        double obs_cand = 0.0;
        const bool obs_ok = GpuBaFinishCandidateCost(st.get(), &obs_cand);
        pr.residual_seconds += Seconds(t_res);
        ++pr.residual_evals;
        if (!pr_ok || !obs_ok || !std::isfinite(obs_cand + prior_cand))
          return std::numeric_limits<double>::infinity();
        return obs_cand + prior_cand;
      };

      double cand_cost = eval_trial(1.0);
      if (packed.is_constrained) {
        // Match Ceres TrustRegionMinimizer::DoLineSearch (Armijo + 2-point quadratic contraction):
        // initial_gradient = g_unscaled^T delta = g_y_scaled . dy + g_z_scaled . dz.
        double g_dot_d = pt_g_dot_dy;
        for (int i = 0; i < N; ++i)
          g_dot_d += g_z_scaled[size_t(i)] * dz[size_t(i)];
        if (g_dot_d < 0.0 &&
            (!std::isfinite(cand_cost) || cand_cost > x_cost + 1e-4 * g_dot_d)) {
          bool ls_success = false;
          double a_cur = 1.0;
          double c_cur = cand_cost;
          for (int ls = 1; ls < 20; ++ls) {
            double a_next = 0.5 * a_cur;
            if (std::isfinite(c_cur)) {
              const double denom = 2.0 * (c_cur - x_cost - g_dot_d * a_cur);
              if (denom > 0.0)
                a_next = -(g_dot_d * a_cur * a_cur) / denom;
              a_next = std::clamp(a_next, 1e-3 * a_cur, 0.9 * a_cur);
            }
            if (a_next < 1e-9)
              break;
            a_cur = a_next;
            c_cur = eval_trial(a_cur);
            if (std::isfinite(c_cur) && c_cur <= x_cost + 1e-4 * g_dot_d * a_cur) {
              cand_cost = c_cur;
              ls_success = true;
              break;
            }
          }
          if (!ls_success) {
            // Match Ceres DoLineSearch: on failure leave delta at alpha=1 so LM rejects & shrinks.
            cand_cost = eval_trial(1.0);
          }
        }
      }

      const double cost_change =
          std::isfinite(cand_cost) ? (x_cost - cand_cost) : -std::numeric_limits<double>::infinity();
      const double relative_decrease =
          std::isfinite(cand_cost) ? (cost_change / model_cost_change)
                                   : -std::numeric_limits<double>::infinity();

      // Match Ceres TrustRegionMinimizer: check FunctionToleranceReached() before IsStepSuccessful().
      if (std::isfinite(cand_cost) && std::abs(cost_change) <= fn_tol * x_cost) {
        const bool step_accepted = cand_cost < x_cost;
        if (step_accepted) {
          GpuBaAcceptCandidateState(st.get());
          cur_img.swap(cand_img);
          cur_cam = cand_cam;
          cur_rig = cand_rig;
          x_cost = cand_cost;
          ++pr.successful_steps;
        }
        pr.iteration_profile.push_back({{"iteration", iter},
                                        {"seconds", Seconds(t_iter)},
                                        {"step_solver_seconds", step_solver_seconds},
                                        {"linear_iterations", lin_res.iterations},
                                        {"cost", x_cost},
                                        {"cost_change", step_accepted ? cost_change : 0.0},
                                        {"gradient_max_norm", cur_grad_max},
                                        {"trust_region_radius", radius},
                                        {"valid", true},
                                        {"accepted", step_accepted}});
        pr.usable = true;
        pr.converged = true;
        pr.termination = "CONVERGENCE";
        pr.message = "Function tolerance reached";
        pr.final_cost = x_cost;
        return pr;
      }

      const bool accepted = std::isfinite(cand_cost) && (relative_decrease > kMinRelativeDecrease);
      if (accepted) {
        GpuBaAcceptCandidateState(st.get());
        cur_img.swap(cand_img);
        cur_cam = cand_cam;
        cur_rig = cand_rig;
        x_cost = cand_cost;
        ++pr.successful_steps;
        const double t = 2.0 * relative_decrease - 1.0;
        radius = std::min(kMaxRadius, radius / std::max(1.0 / 3.0, 1.0 - t * t * t));
        decrease_factor = 2.0;
        const double rel_drop = std::max(0.0, cost_change) / std::max(1.0, x_cost);
        const double target_eta = 0.5 * std::sqrt(rel_drop);
        forcing_eta = std::clamp(std::min(forcing_eta, std::max(0.5 * forcing_eta, target_eta)),
                                 1e-4, 0.1);
        reuse_diagonal = false;
      } else {
        ++pr.unsuccessful_steps;
        radius /= decrease_factor;
        decrease_factor *= 2.0;
        forcing_eta = std::max(1e-4, 0.5 * forcing_eta);
        reuse_diagonal = true;
      }

      pr.iteration_profile.push_back({{"iteration", iter},
                                      {"seconds", Seconds(t_iter)},
                                      {"step_solver_seconds", step_solver_seconds},
                                      {"linear_iterations", lin_res.iterations},
                                      {"cost", x_cost},
                                      {"cost_change", accepted ? cost_change : 0.0},
                                      {"gradient_max_norm", cur_grad_max},
                                      {"trust_region_radius", radius},
                                      {"valid", true},
                                      {"accepted", accepted}});

      if (Seconds(last_log) >= 25.0) {
        Log("BA iteration " + std::to_string(iter) + ", cost " + std::to_string(x_cost));
        last_log = Clock::now();
      }
      if (radius < kMinRadius) {
        pr.usable = true;
        pr.converged = true;
        pr.termination = "CONVERGENCE";
        pr.message = "Trust region radius < min_trust_region_radius";
        pr.final_cost = x_cost;
        return pr;
      }
    }

    pr.usable = true;
    pr.converged = false;
    pr.termination = "NO_CONVERGENCE";
    pr.message = "Maximum number of iterations reached";
    pr.final_cost = x_cost;
    return pr;
  };

  PassResult res = run_pass(use_dense);
  bool cuda_fallback_iterative = false;
  if (!res.usable && use_dense) {
    Log("BA GPU_DENSE_SCHUR failed (" + res.message +
        "); resetting untouched inputs and retrying GPU_ITERATIVE_SCHUR");
    GpuBaReleaseDenseBuffers(st.get());
    use_dense = false;
    cuda_fallback_iterative = true;
    res = run_pass(false);
  }
  if (!res.usable)
    throw std::runtime_error("GPU BA failed: " + res.message);

  // Commit accepted GPU solution back to host Reconstruction & ShutterMotion.
  std::vector<double> final_pts(packed.tracks.size() * 3, 0.0);
  GpuBaDownloadPoints(st.get(), final_pts.data());
  for (size_t ti = 0; ti < packed.tracks.size(); ++ti) {
    if (packed.tracks[ti].is_fixed)
      continue;
    m.points[packed.tracks[ti].orig_point_id].xyz =
        Eigen::Vector3d(final_pts[ti * 3 + 0], final_pts[ti * 3 + 1], final_pts[ti * 3 + 2]);
  }
  const int img_stride = packed.shutter ? 13 : 7;
  for (size_t di = 0; di < packed.images.size(); ++di) {
    const uint32_t oid = packed.images[di].orig_image_id;
    const double* src = cur_img.data() + di * size_t(img_stride);
    std::copy_n(src, 7, m.images[oid].pose.params.data());
    if (packed.shutter) {
      std::copy_n(src + 7, 3, opt.shutter->rotation[oid].data());
      if (packed.images[di].v_var)
        std::copy_n(src + 10, 3, opt.shutter->velocity[oid].data());
    }
  }
  const int cam_stride = packed.shutter ? 9 : 8;
  for (const uint32_t cid : packed.used_cameras) {
    const double* src = cur_cam.data() + size_t(cid * cam_stride);
    std::copy_n(src, 8, m.cameras[cid].params.data());
    if (packed.shutter)
      opt.shutter->readout[cid] = src[8];
  }
  if (packed.metric)
    m.gauge_baseline =
        (m.images[m.gauge_image].pose.Center() - m.images[m.scale_image].pose.Center()).norm();
  for (const auto& c : m.cameras)
    c.Radius();

  bool cg_truncated_termination = false;
  if (!use_dense && res.termination == "CONVERGENCE" && !res.iteration_profile.empty()) {
    const auto& last_it = res.iteration_profile.back();
    if (last_it.at("linear_iterations").get<int>() >= max_cg_iters &&
        last_it.at("gradient_max_norm").get<double>() > 1e4) {
      cg_truncated_termination = true;
      Log("BA warning: terminated at CG limit (" +
          std::to_string(last_it.at("linear_iterations").get<int>()) +
          ") with gradient_max_norm=" +
          std::to_string(last_it.at("gradient_max_norm").get<double>()));
    }
  }

  const double elapsed = Seconds(started);
  const double linear_solver_seconds =
      res.dense_solve_seconds + res.bcj_update_seconds + res.gpu_cg_seconds + res.backsub_seconds;
  const std::string solver_name = use_dense ? "GPU_DENSE_SCHUR" : "GPU_ITERATIVE_SCHUR";

  Log("GPU BA Report: Solver: " + solver_name + ", Iterations: " +
      std::to_string(res.iteration_profile.size()) + ", Initial cost: " +
      std::to_string(res.initial_cost) + ", Final cost: " + std::to_string(res.final_cost) +
      ", Termination: " + res.termination + " (" + std::to_string(elapsed) + " s)");
  if (elapsed >= 5.0)
    Log("BA timing: build " + std::to_string(build_seconds) + " s, elim " +
        std::to_string(res.gpu_elim_seconds) + " s, linear " +
        std::to_string(linear_solver_seconds) + " s (bcj " +
        std::to_string(res.bcj_update_seconds) + " s, cg " + std::to_string(res.gpu_cg_seconds) +
        " s, backsub " + std::to_string(res.backsub_seconds) + " s), prior " +
        std::to_string(res.prior_seconds) + " s, residual " + std::to_string(res.residual_seconds) +
        " s, linear iterations " + std::to_string(res.linear_iterations) +
        (use_dense ? std::string()
                   : (", bcj_rho " + std::to_string(res.bcj_rho) + ", bcj_alpha " +
                      std::to_string(res.bcj_alpha) + ", bcj_g " +
                      std::to_string(res.bcj_global_dim) + ", coarse_dim " +
                      std::to_string(res.coarse_dim) + ", coarse_ready " +
                      std::to_string(int(res.coarse_ready)))));

  return Json{
      {"stage", stage},
      {"seconds", elapsed},
      {"iterations", res.iteration_profile.size()},
      {"initial_cost", res.initial_cost},
      {"final_cost", res.final_cost},
      {"images", packed.used_images.size()},
      {"variable_images", packed.variable_image_count},
      {"metric_constraints", packed.metric},
      {"rig_frames", prior.RigFrames()},
      {"relative_rotation_priors", prior.RelativeRotationCount()},
      {"relative_position_priors", prior.RelativePositionCount()},
      {"body_relative_position_priors", prior.BodyRelativePositionCount()},
      {"shutter_velocity_priors", prior.ShutterVelocityPriorCount()},
      {"kinematic_velocity_pairs", prior.KinematicPairCount()},
      {"rolling_shutter", packed.shutter},
      {"observations", packed.observations},
      {"solver", solver_name},
      {"cuda_dense", use_dense},
      {"cuda_fallback_iterative", cuda_fallback_iterative},
      {"explicit_schur", true},
      {"build_seconds", build_seconds},
      {"linear_solver_seconds", linear_solver_seconds},
      {"jacobian_seconds", res.gpu_elim_seconds},
      {"timing",
       {{"gpu_elim_seconds", res.gpu_elim_seconds},
        {"bcj_update_seconds", res.bcj_update_seconds},
        {"gpu_cg_seconds", res.gpu_cg_seconds},
        {"dense_solve_seconds", res.dense_solve_seconds},
        {"prior_seconds", res.prior_seconds},
        {"backsub_seconds", res.backsub_seconds},
        {"residual_seconds", res.residual_seconds},
        {"s_upper_mb", s_upper_mb},
        {"bcj_rho", res.bcj_rho},
        {"bcj_alpha", res.bcj_alpha},
        {"bcj_global_dim", res.bcj_global_dim},
        {"coarse_dim", res.coarse_dim},
        {"coarse_ready", res.coarse_ready}}},
      {"threads", ba_threads},
      {"preconditioner", use_dense ? "NONE" : "BORDERED_CLUSTER_JACOBI"},
      {"termination", res.termination},
      {"termination_message", res.message},
      {"successful_steps", res.successful_steps},
      {"unsuccessful_steps", res.unsuccessful_steps},
      {"residual_evaluations", res.residual_evals},
      {"jacobian_evaluations", res.jacobian_evals},
      {"linear_solves", res.linear_solves},
      {"linear_iterations", res.linear_iterations},
      {"maximum_linear_iterations", res.max_linear_iterations},
      {"linear_iteration_limit_hits", res.linear_limit_hits},
      {"max_linear_solver_iterations", use_dense ? 1 : max_cg_iters},
      {"cg_truncated_termination", cg_truncated_termination},
      {"function_tolerance", fn_tol},
      {"iteration_profile", res.iteration_profile},
      {"converged", res.converged && !cg_truncated_termination}};
}

}  // namespace geosun
