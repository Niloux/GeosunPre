#include "sfm/gpu_ba.h"
#include "../dependencies/ceres_explicit_schur_precond.hpp"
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
      packed.obs.size() * sizeof(GpuBaObs) + packed.tracks.size() * (sizeof(GpuBaTrackMeta) + 128) +
      packed.planes.size() * sizeof(GpuBaPlane) +
      size_t(packed.bucket2_obs_total) * 36 * sizeof(double) +
      n_f * bitset_words_per_row * sizeof(uint32_t) +
      size_t(packed.total_f_tangent_dim) * 128;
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
        num_threads(
            std::clamp(opt.workers, 1, std::max(1, int(std::thread::hardware_concurrency())))),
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
  }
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

  // Pre-allocate contiguous dense storage for every upper-triangle prior block pair.
  std::unordered_map<uint64_t, size_t> pair_to_idx;
  pair_to_idx.reserve(impl_->block_pairs.size() * 2);
  size_t total_vals = 0;
  out_blocks->blocks.reserve(impl_->block_pairs.size());
  for (const auto& [rb, cb] : impl_->block_pairs) {
    const int rsz = impl_->f_blk_size[size_t(rb)];
    const int csz = impl_->f_blk_size[size_t(cb)];
    const uint64_t key = (uint64_t(uint32_t(rb)) << 32) | uint64_t(uint32_t(cb));
    pair_to_idx[key] = out_blocks->blocks.size();
    out_blocks->blocks.push_back({rb, cb, rsz, csz, int(total_vals)});
    total_vals += size_t(rsz) * size_t(csz);
  }
  out_blocks->values.assign(total_vals, 0.0);

  // Accumulate scaled J_p^T J_p and diagonal row by row (tiny: ~15k rows, <= 5 blocks/row).
  for (int r = 0; r < jac.num_rows; ++r) {
    const int beg = jac.rows[size_t(r)];
    const int end = jac.rows[size_t(r + 1)];
    for (int i = beg; i < end; ++i) {
      const int ci = jac.cols[size_t(i)];
      const double vi = jac.values[size_t(i)] * s_f[size_t(ci)];
      (*out_diag)[size_t(ci)] += vi * vi;
      const int bi = impl_->col_to_f_blk[size_t(ci)];
      const int li = ci - impl_->f_blk_pos[size_t(bi)];
      for (int j = beg; j < end; ++j) {
        const int cj = jac.cols[size_t(j)];
        const int bj = impl_->col_to_f_blk[size_t(cj)];
        if (bi > bj)
          continue;
        const double vj = jac.values[size_t(j)] * s_f[size_t(cj)];
        const int lj = cj - impl_->f_blk_pos[size_t(bj)];
        const uint64_t key = (uint64_t(uint32_t(bi)) << 32) | uint64_t(uint32_t(bj));
        const auto it = pair_to_idx.find(key);
        if (it == pair_to_idx.end())
          throw std::runtime_error("PriorSubproblem encountered unlisted block pair");
        const auto& blk = out_blocks->blocks[it->second];
        out_blocks->values[size_t(blk.data_offset + li * blk.c_size + lj)] += vi * vj;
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

// Reusable bridge between GPU S_upper and CPU geosun_ceres::BorderedClusterJacobiCore.
class GpuBaBcjBridge {
 public:
  void InitStructure(GpuBaCudaState* st, const std::vector<int>& f_blk_size,
                     const std::vector<int>& f_blk_pos, const std::vector<int>& row_ptr,
                     const std::vector<int>& col_blk, const std::vector<int64_t>& val_offset) {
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
    core_.BuildStructureFromEdges(f_blk_size, f_blk_pos, edges, 192, 48);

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
  }

  bool Initialized() const { return initialized_; }

 private:
  bool initialized_ = false;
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
  GpuBaBcjBridge bcj;
  bcj.InitStructure(st.get(), f_size, f_pos, row_ptr, col_blk, val_offset);
  bcj.UpdateNumeric(st.get(), opt.workers);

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

}  // namespace geosun
