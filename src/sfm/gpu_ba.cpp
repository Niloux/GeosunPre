#include "sfm/gpu_ba.h"
#include "gpu/device.h"
#include "sfm/optimization_internal.h"
#include <ceres/crs_matrix.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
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

}  // namespace geosun
