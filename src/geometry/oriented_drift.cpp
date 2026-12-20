#include "geometry/oriented_drift.h"
#include "core/image_ops.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace geosun {
namespace {
constexpr size_t kMinTrackLength = 3;
constexpr double kMaxReprojPx = 1.5;
constexpr double kMinParallaxDeg = 1.5;
constexpr double kMaxSigmaM = 0.05;

struct BucketKey {
  OrientedDriftGrid::VoxelKey voxel;
  int bin = 0;
  bool operator==(const BucketKey& o) const noexcept {
    return voxel == o.voxel && bin == o.bin;
  }
};

struct BucketKeyHash {
  size_t operator()(const BucketKey& k) const noexcept {
    const size_t h = OrientedDriftGrid::VoxelKeyHash{}(k.voxel);
    return h ^ (size_t(k.bin) * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
  }
};

Eigen::Vector3f DecodeOctahedralNormal(uint32_t code) {
  const uint32_t hi = code >> 16;
  const uint32_t lo = code & 65535u;
  if (code == 0u || hi == 0u || lo == 0u)
    return Eigen::Vector3f::Zero();
  float x = float(hi - 1u) / 65534.f * 2.f - 1.f;
  float y = float(lo - 1u) / 65534.f * 2.f - 1.f;
  const float z = 1.f - std::abs(x) - std::abs(y);
  if (z < 0.f) {
    const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
    const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
    x = fx;
    y = fy;
  }
  const float len = std::sqrt(x * x + y * y + z * z);
  if (!(len > 1e-6f) || !std::isfinite(len))
    return Eigen::Vector3f::Zero();
  const float inv = 1.f / len;
  return {x * inv, y * inv, z * inv};
}

double QuantileInPlace(std::vector<double>& v, double q) {
  if (v.empty())
    return 0.0;
  const double at = std::clamp(q, 0.0, 1.0) * double(v.size() - 1);
  const size_t i = size_t(at);
  const size_t j = std::min(i + 1, v.size() - 1);
  std::nth_element(v.begin(), v.begin() + ptrdiff_t(i), v.end());
  const double low = v[i];
  if (i == j)
    return low;
  const double high = *std::min_element(v.begin() + ptrdiff_t(i + 1), v.end());
  return low + (at - double(i)) * (high - low);
}
}  // namespace

int OrientedDriftGrid::DominantAxisBin(const Eigen::Vector3d& n_world) {
  if (!n_world.allFinite())
    return -1;
  const double ax = std::abs(n_world.x());
  const double ay = std::abs(n_world.y());
  const double az = std::abs(n_world.z());
  if (ax < 1e-9 && ay < 1e-9 && az < 1e-9)
    return -1;
  if (ax >= ay && ax >= az)
    return n_world.x() >= 0.0 ? 0 : 1;
  if (ay >= az)
    return n_world.y() >= 0.0 ? 2 : 3;
  return n_world.z() >= 0.0 ? 4 : 5;
}

Eigen::Vector3d OrientedDriftGrid::AxisForBin(int bin) {
  switch (bin) {
    case 0:
      return {1.0, 0.0, 0.0};
    case 1:
      return {-1.0, 0.0, 0.0};
    case 2:
      return {0.0, 1.0, 0.0};
    case 3:
      return {0.0, -1.0, 0.0};
    case 4:
      return {0.0, 0.0, 1.0};
    case 5:
      return {0.0, 0.0, -1.0};
    default:
      return Eigen::Vector3d::Zero();
  }
}

OrientedDriftGrid::VoxelKey OrientedDriftGrid::VoxelOf(const Eigen::Vector3d& world_xyz) {
  return {int32_t(std::floor(world_xyz.x() / kVoxelSizeM)),
          int32_t(std::floor(world_xyz.y() / kVoxelSizeM)),
          int32_t(std::floor(world_xyz.z() / kVoxelSizeM))};
}

bool OrientedDriftGrid::IsDrifted(const Eigen::Vector3d& world_xyz,
                                  const Eigen::Vector3d& world_normal) const {
  if (drifted_voxels.empty() || !world_xyz.allFinite())
    return false;
  const int bin = DominantAxisBin(world_normal);
  if (bin < 0)
    return false;
  const auto it = drifted_voxels.find(VoxelOf(world_xyz));
  return it != drifted_voxels.end() && ((it->second & uint8_t(1u << bin)) != 0u);
}

bool OrientedDriftGrid::IsDriftedFacing(const Eigen::Vector3d& world_xyz,
                                        const Eigen::Vector3d& view_dir_to_cam) const {
  if (drifted_voxels.empty() || !world_xyz.allFinite() || !view_dir_to_cam.allFinite())
    return false;
  const double len = view_dir_to_cam.norm();
  if (!(len > 1e-9))
    return false;
  const auto it = drifted_voxels.find(VoxelOf(world_xyz));
  if (it == drifted_voxels.end())
    return false;
  const Eigen::Vector3d v = view_dir_to_cam / len;
  const uint8_t mask = it->second;
  for (int b = 0; b < 6; ++b) {
    if ((mask & uint8_t(1u << b)) && AxisForBin(b).dot(v) > kFacingMinDot)
      return true;
  }
  return false;
}

Reconstruction PrepareDriftModelForExport(const Reconstruction& raw_drift,
                                          const Reconstruction& selected,
                                          const ShutterMotion* uncropped_motion,
                                          const std::array<CropWindow, 2>* windows, int workers) {
  Reconstruction prepared = raw_drift;
  const size_t n_sel = selected.images.size();
  for (size_t id = 0; id < prepared.images.size(); ++id) {
    if (id >= n_sel || !selected.images[id].registered) {
      prepared.images[id].registered = false;
      prepared.images[id].pixels.clear();
      prepared.images[id].points.clear();
    }
  }
  if (uncropped_motion)
    prepared = OriginalPhotoObservations(prepared, *uncropped_motion, std::max(1, workers));
  if (windows) {
    for (int c = 0; c < 2; ++c) {
      prepared.cameras[size_t(c)].width = (*windows)[size_t(c)].width;
      prepared.cameras[size_t(c)].height = (*windows)[size_t(c)].height;
      prepared.cameras[size_t(c)].params[2] -= (*windows)[size_t(c)].x;
      prepared.cameras[size_t(c)].params[3] -= (*windows)[size_t(c)].y;
    }
    for (auto& img : prepared.images) {
      if (!img.registered)
        continue;
      const Eigen::Vector2d offset((*windows)[img.camera].x, (*windows)[img.camera].y);
      for (auto& px : img.pixels)
        px -= offset;
    }
  }
  return prepared;
}

OrientedDriftGrid BuildOrientedDriftGrid(
    const Scene& scene, const Reconstruction& drift_model, const Reconstruction& delivery_model,
    const fs::path& masks_dir, const SupervisionOptions& options,
    const SupervisionLasProjections& las_proj, const ShutterMotion* motion) {
  const auto started = Clock::now();
  OrientedDriftGrid out;

  const size_t n_images = std::min(drift_model.images.size(), delivery_model.images.size());
  std::vector<uint8_t> img_usable(n_images, 0);
  std::vector<Eigen::Vector3d> cam_centers(n_images, Eigen::Vector3d::Zero());
  std::vector<Eigen::Matrix3d> cam_rot_cw(n_images, Eigen::Matrix3d::Identity());
  for (size_t id = 0; id < n_images; ++id) {
    if (drift_model.images[id].registered && delivery_model.images[id].registered) {
      img_usable[id] = 1;
      cam_centers[id] = delivery_model.images[id].pose.Center();
      cam_rot_cw[id] = delivery_model.images[id].pose.Rotation().toRotationMatrix();
    }
  }

  // 1) Pure-geometry 4-check gate over delivery-registered observations (decoupled from LAS).
  const double max_parallax_cos = std::cos(kMinParallaxDeg * Pi / 180.0);
  struct ImageFeatureRef {
    uint32_t feature = 0;
    uint64_t pid = 0;
  };
  std::vector<std::vector<ImageFeatureRef>> per_image_obs(n_images);
  size_t gated_points = 0;
  std::vector<Observation> valid_obs;
  std::vector<Eigen::Vector3d> dirs;

  for (uint64_t pid = 0; pid < drift_model.points.size(); ++pid) {
    const auto& pt = drift_model.points[pid];
    if (pt.track.size() < kMinTrackLength || !pt.xyz.allFinite() || !std::isfinite(pt.error) ||
        pt.error < 0.0 || pt.error > kMaxReprojPx)
      continue;
    valid_obs.clear();
    for (const auto& o : pt.track) {
      if (o.image < n_images && img_usable[o.image] &&
          o.feature < drift_model.images[o.image].pixels.size())
        valid_obs.push_back(o);
    }
    if (valid_obs.size() < kMinTrackLength)
      continue;

    dirs.clear();
    dirs.reserve(valid_obs.size());
    bool parallax_ok = false;
    for (const auto& o : valid_obs) {
      const Eigen::Vector3d d = cam_centers[o.image] - pt.xyz;
      const double len = d.norm();
      if (!(len > 1e-6))
        continue;
      const Eigen::Vector3d du = d / len;
      for (const auto& prev : dirs) {
        if (du.dot(prev) <= max_parallax_cos) {
          parallax_ok = true;
          break;
        }
      }
      dirs.push_back(du);
    }
    if (!parallax_ok)
      continue;

    Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
    size_t jacobian_count = 0;
    for (const auto& o : valid_obs) {
      const auto& img = delivery_model.images[o.image];
      const Eigen::Vector3d v = img.pose.Apply(pt.xyz);
      if (!(v.squaredNorm() > 1e-12))
        continue;
      const Eigen::Matrix<double, 2, 3> j =
          delivery_model.cameras[img.camera].ProjectionJacobian(v) * cam_rot_cw[o.image];
      if (!j.allFinite())
        continue;
      info.noalias() += j.transpose() * j;
      ++jacobian_count;
    }
    if (jacobian_count < kMinTrackLength)
      continue;
    const auto eigen =
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(info).eigenvalues().eval();
    const double sigma = std::max(0.5, pt.error) / std::sqrt(std::max(eigen[0], 1e-18));
    if (!(sigma <= kMaxSigmaM))
      continue;

    ++gated_points;
    for (const auto& o : valid_obs)
      per_image_obs[o.image].push_back({o.feature, pid});
  }

  // 2) Sequential scan of las_proj.bin to collect signed SfM - LAS ray residuals per oriented voxel.
  std::vector<uint32_t> scan_order;
  scan_order.reserve(n_images);
  for (uint32_t id = 0; id < uint32_t(n_images); ++id) {
    if (img_usable[id] && !per_image_obs[id].empty() && id < las_proj.records.size() &&
        las_proj.records[id].valid)
      scan_order.push_back(id);
  }
  std::sort(scan_order.begin(), scan_order.end(), [&](uint32_t a, uint32_t b) {
    return las_proj.records[a].offset < las_proj.records[b].offset;
  });

  struct ExtractedObs {
    OrientedDriftGrid::VoxelKey voxel;
    int bin = 0;
    double err = 0.0;
    uint64_t pid = 0;
  };
  struct BucketSample {
    double err = 0.0;
    uint64_t pid = 0;
  };
  struct PointSample {
    double err = 0.0;
    OrientedDriftGrid::VoxelKey voxel;
    int bin = 0;
  };
  std::unordered_map<BucketKey, std::vector<BucketSample>, BucketKeyHash> buckets;
  std::unordered_map<uint64_t, std::vector<PointSample>> point_samples;
  uint64_t valid_las_obs = 0;
  uint64_t glass_or_large_jump_skipped = 0;

  if (!scan_order.empty() && !las_proj.las_proj_path.empty()) {
    const std::array<Camera, 2> grid_cams = {
        MapCamera(delivery_model.cameras[0], options.max_size),
        MapCamera(delivery_model.cameras[1], options.max_size)};
    std::vector<std::vector<ExtractedObs>> per_scan_obs(scan_order.size());
    std::vector<uint64_t> per_scan_skipped(scan_order.size(), 0);
    const int n_workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);

    ParallelFor(scan_order.size(), n_workers, 4, [&](size_t sidx) {
      const uint32_t id = scan_order[sidx];
      const auto& rec = las_proj.records[id];
      const uint32_t cid = delivery_model.images[id].camera;
      const Camera& src_cam = delivery_model.cameras[cid];
      const Camera& grid_cam = grid_cams[cid];
      if (rec.width != grid_cam.width || rec.height != grid_cam.height)
        return;
      const int gw = rec.width, gh = rec.height;
      const size_t n_px = size_t(gw) * size_t(gh);

      std::ifstream las_in(las_proj.las_proj_path, std::ios::binary);
      if (!las_in)
        throw std::runtime_error("Cannot read LAS projection cache for oriented drift grid");
      las_in.seekg(std::streamoff(rec.offset), std::ios::beg);
      std::vector<uint8_t> packed_buf(size_t(rec.bytes));
      if (rec.bytes > 0 && !las_in.read(reinterpret_cast<char*>(packed_buf.data()),
                                        std::streamsize(rec.bytes)))
        throw std::runtime_error("Truncated LAS projection cache in oriented drift grid");
      std::vector<float> las_depth(n_px, 0.f);
      std::vector<uint32_t> las_normals(n_px, 0u);
      UnpackLasProjectionRecord(packed_buf.data(), size_t(rec.bytes), n_px, las_depth.data(),
                                las_normals.data());

      Image allowed;
      const uint8_t* allowed_ptr = nullptr;
      if (!masks_dir.empty()) {
        allowed = BuildSupervisionAllowedMask(scene, masks_dir, id, grid_cam, options);
        allowed_ptr = allowed.Data<uint8_t>();
      }

      const double sx = double(gw) / double(src_cam.width);
      const double sy = double(gh) / double(src_cam.height);
      const Pose& pose = delivery_model.images[id].pose;
      const Eigen::Matrix3d r_wc = cam_rot_cw[id].transpose();
      const Eigen::Vector3d& cam_center = cam_centers[id];
      const bool rolling = motion != nullptr && id < motion->rotation.size();

      auto& local_out = per_scan_obs[sidx];
      local_out.reserve(per_image_obs[id].size());
      uint64_t local_skipped = 0;

      for (const auto& obs : per_image_obs[id]) {
        const Eigen::Vector2d& px = drift_model.images[id].pixels[obs.feature];
        const int ix = int(std::floor(px.x() * sx));
        const int iy = int(std::floor(px.y() * sy));
        if (ix < 0 || ix >= gw || iy < 0 || iy >= gh)
          continue;
        const size_t idx = size_t(iy) * size_t(gw) + size_t(ix);
        if (allowed_ptr && !allowed_ptr[idx])
          continue;
        const float d_las_f = las_depth[idx];
        const uint32_t n_code = las_normals[idx];
        if (!(d_las_f > float(OrientedDriftGrid::kMinLasDepthM)) || !std::isfinite(d_las_f) ||
            n_code == 0u)
          continue;
        const Eigen::Vector3f n_cam_f = DecodeOctahedralNormal(n_code);
        if (n_cam_f.squaredNorm() < 0.25f)
          continue;

        const Eigen::Vector3d v_ref = pose.Apply(drift_model.points[obs.pid].xyz);
        Eigen::Vector3d v_cam = v_ref;
        Eigen::Vector3d n_ref = n_cam_f.cast<double>();
        double s_rs = 0.0;
        if (rolling) {
          s_rs = motion->axis ? (double(iy) + 0.5 - 0.5 * double(gh)) / double(gh)
                              : (double(ix) + 0.5 - 0.5 * double(gw)) / double(gw);
          v_cam = motion->Apply(id, cid, s_rs, v_ref);
          n_ref = RodriguesMatrix(-s_rs * motion->rotation[id]) * n_ref;
        }
        const double d_sfm = v_cam.norm();
        const double err = d_sfm - double(d_las_f);
        if (!std::isfinite(err))
          continue;
        if (std::abs(err) > OrientedDriftGrid::kMaxAbsErrM) {
          ++local_skipped;
          continue;
        }

        const Eigen::Vector3d n_world = r_wc * n_ref;
        const int bin = OrientedDriftGrid::DominantAxisBin(n_world);
        if (bin < 0)
          continue;

        const Eigen::Vector3d r_cam = grid_cam.Ray({double(ix) + 0.5, double(iy) + 0.5});
        const Eigen::Vector3d p_ref =
            rolling ? motion->Reference(id, cid, s_rs, double(d_las_f) * r_cam)
                    : (double(d_las_f) * r_cam).eval();
        const Eigen::Vector3d x_las = cam_center + r_wc * p_ref;
        const OrientedDriftGrid::VoxelKey vk = OrientedDriftGrid::VoxelOf(x_las);

        local_out.push_back({vk, bin, err, obs.pid});
      }
      per_scan_skipped[sidx] = local_skipped;
    });

    for (size_t sidx = 0; sidx < scan_order.size(); ++sidx) {
      glass_or_large_jump_skipped += per_scan_skipped[sidx];
      for (const auto& item : per_scan_obs[sidx]) {
        buckets[{item.voxel, item.bin}].push_back({item.err, item.pid});
        point_samples[item.pid].push_back({item.err, item.voxel, item.bin});
        ++valid_las_obs;
      }
    }
  }

  // 3) Judge drifted oriented voxels via 3x3x3 same-normal-bin neighborhood aggregation.
  std::unordered_map<BucketKey, double, BucketKeyHash> drifted_bin_median;
  std::vector<double> errs;
  std::vector<double> abs_errs;
  std::vector<uint64_t> pids;
  std::unordered_map<uint64_t, std::vector<double>> own_pt_errs;

  for (const auto& [bkey, own_samples] : buckets) {
    errs.clear();
    abs_errs.clear();
    pids.clear();
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const BucketKey nb{{bkey.voxel.x + dx, bkey.voxel.y + dy, bkey.voxel.z + dz}, bkey.bin};
          const auto it = buckets.find(nb);
          if (it == buckets.end())
            continue;
          for (const auto& s : it->second) {
            errs.push_back(s.err);
            abs_errs.push_back(std::abs(s.err));
            pids.push_back(s.pid);
          }
        }
      }
    }
    if (errs.size() < OrientedDriftGrid::kMinObs)
      continue;
    std::sort(pids.begin(), pids.end());
    const size_t distinct_pts = size_t(std::unique(pids.begin(), pids.end()) - pids.begin());
    if (distinct_pts < OrientedDriftGrid::kMinPoints)
      continue;
    const double med_err = QuantileInPlace(errs, 0.5);
    const double p75_abs = QuantileInPlace(abs_errs, 0.75);
    if (std::abs(med_err) < OrientedDriftGrid::kMinMedianAbsErrM ||
        p75_abs < OrientedDriftGrid::kMinP75AbsErrM)
      continue;

    // Require >= 1 distinct 3D point inside the own bucket whose own-bucket median agrees in sign
    // with the 3x3x3 neighborhood median and reaches >= 4.5 cm, preventing clean adjacent voxels
    // with opposite-sign noise from inheriting neighbor drift.
    own_pt_errs.clear();
    for (const auto& s : own_samples)
      own_pt_errs[s.pid].push_back(s.err);
    bool own_has_same_sign_drifted_point = false;
    for (auto& [pid, pe] : own_pt_errs) {
      const double own_med = QuantileInPlace(pe, 0.5);
      if (std::abs(own_med) >= OrientedDriftGrid::kMinMedianAbsErrM &&
          (own_med * med_err) > 0.0) {
        own_has_same_sign_drifted_point = true;
        break;
      }
    }
    if (!own_has_same_sign_drifted_point)
      continue;

    out.drifted_voxels[bkey.voxel] |= uint8_t(1u << bkey.bin);
    drifted_bin_median[bkey] = med_err;
  }

  // 4) Emit high-confidence visual SfM seeds lying on drifted oriented surfaces (deterministic order).
  if (!drifted_bin_median.empty()) {
    std::vector<uint64_t> candidate_pids;
    candidate_pids.reserve(point_samples.size());
    for (const auto& [pid, _] : point_samples)
      candidate_pids.push_back(pid);
    std::sort(candidate_pids.begin(), candidate_pids.end());

    std::vector<double> pt_errs;
    for (const uint64_t pid : candidate_pids) {
      const auto& samples = point_samples[pid];
      pt_errs.resize(samples.size());
      for (size_t k = 0; k < samples.size(); ++k)
        pt_errs[k] = samples[k].err;
      const double pt_med = QuantileInPlace(pt_errs, 0.5);
      if (std::abs(pt_med) < OrientedDriftGrid::kMinSeedErrM ||
          std::abs(pt_med) > OrientedDriftGrid::kMaxAbsErrM)
        continue;
      bool matched_drifted = false;
      for (const auto& s : samples) {
        const auto it = drifted_bin_median.find({s.voxel, s.bin});
        if (it != drifted_bin_median.end() && (it->second * pt_med) > 0.0) {
          matched_drifted = true;
          break;
        }
      }
      if (!matched_drifted)
        continue;
      const auto& mp = drift_model.points[pid];
      out.seeds.push_back({mp.xyz.cast<float>(), mp.color});
    }
  }

  out.report = {{"enabled", true},
                {"voxel_size_m", OrientedDriftGrid::kVoxelSizeM},
                {"max_abs_err_m", OrientedDriftGrid::kMaxAbsErrM},
                {"min_median_abs_err_m", OrientedDriftGrid::kMinMedianAbsErrM},
                {"min_p75_abs_err_m", OrientedDriftGrid::kMinP75AbsErrM},
                {"min_points", OrientedDriftGrid::kMinPoints},
                {"min_observations", OrientedDriftGrid::kMinObs},
                {"gated_sfm_points", gated_points},
                {"valid_las_observations", valid_las_obs},
                {"glass_or_jump_skipped", glass_or_large_jump_skipped},
                {"candidate_oriented_voxels", buckets.size()},
                {"drifted_oriented_voxels", drifted_bin_median.size()},
                {"drifted_voxels", out.drifted_voxels.size()},
                {"drifted_sfm_seeds", out.seeds.size()},
                {"build_seconds", Seconds(started)}};
  return out;
}

Image BuildPreMogeDriftGrid(const MonocularLens& lens, const Pose& pose,
                            const Eigen::Vector3d* omega, int axis, const Image* las_depth,
                            const std::vector<uint32_t>* las_normal_codes,
                            const OrientedDriftGrid& drift, bool dilate) {
  if (drift.Empty() || !las_depth || las_depth->Empty())
    return {};
  const int w = lens.grid.width, h = lens.grid.height;
  if (las_depth->type != PixelType::F32 || las_depth->channels != 1 || las_depth->width != w ||
      las_depth->height != h)
    throw std::runtime_error("LAS depth map differs from supervision grid in BuildPreMogeDriftGrid");

  const size_t pixels = size_t(w) * size_t(h);
  const bool has_normals = las_normal_codes && las_normal_codes->size() == pixels;
  const bool rolling = omega && !omega->isZero();
  std::vector<Eigen::Matrix3d> r_neg;
  if (rolling) {
    const int axis_len = axis ? h : w;
    r_neg.resize(size_t(axis_len));
    for (int c = 0; c < axis_len; ++c) {
      const double s = (c + 0.5 - 0.5 * axis_len) / axis_len;
      r_neg[size_t(c)] = RodriguesMatrix(-s * (*omega));
    }
  }
  const Eigen::Matrix3d r_wc = pose.Rotation().toRotationMatrix().transpose();
  const Eigen::Vector3d cam_center = pose.Center();
  Image raw = Image::Create(w, h, 1, PixelType::U8, true);
  bool any_hit = false;

  for (int y = 0; y < h; ++y) {
    const float* d_row = las_depth->Row<float>(y);
    const float* ray_row = lens.rays.Row<float>(y);
    uint8_t* dst = raw.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      const float d = d_row[x];
      if (!(d > float(OrientedDriftGrid::kMinLasDepthM)) || !std::isfinite(d))
        continue;
      const float* r_cv = ray_row + 3 * x;
      if (r_cv[0] == 0.f && r_cv[1] == 0.f && r_cv[2] == 0.f)
        continue;
      Eigen::Vector3d r_ref(r_cv[0], r_cv[1], r_cv[2]);
      const int line = axis ? y : x;
      if (rolling)
        r_ref = (r_neg[size_t(line)] * r_ref).normalized();
      const Eigen::Vector3d dw = r_wc * r_ref;
      const Eigen::Vector3d x_las = cam_center + double(d) * dw;

      bool hit = false;
      const size_t idx = size_t(y) * size_t(w) + size_t(x);
      if (has_normals && (*las_normal_codes)[idx] != 0u) {
        const Eigen::Vector3f n_cam = DecodeOctahedralNormal((*las_normal_codes)[idx]);
        if (n_cam.squaredNorm() >= 0.25f) {
          const Eigen::Vector3d n_cam_d = n_cam.cast<double>();
          const Eigen::Vector3d n_ref =
              rolling ? (r_neg[size_t(line)] * n_cam_d).eval() : n_cam_d;
          hit = drift.IsDrifted(x_las, r_wc * n_ref);
        } else {
          hit = drift.IsDriftedFacing(x_las, -dw);
        }
      } else {
        hit = drift.IsDriftedFacing(x_las, -dw);
      }
      if (hit) {
        dst[x] = 255;
        any_hit = true;
      }
    }
  }
  if (!any_hit)
    return {};
  return dilate ? Dilate(raw, 5, 5, MorphShape::Rect, BorderMode::Constant, 0.0) : raw;
}

Image BuildPostMogeDriftGrid(const MonocularLens& lens, const Pose& pose,
                             const Eigen::Vector3d* omega, int axis, const Image& metric_depth,
                             const Image& normal_rgb, const Image& allowed,
                             const OrientedDriftGrid& drift) {
  if (drift.Empty() || metric_depth.Empty() || normal_rgb.Empty())
    return {};
  const int w = lens.grid.width, h = lens.grid.height;
  if (metric_depth.type != PixelType::F32 || metric_depth.channels != 1 ||
      metric_depth.width != w || metric_depth.height != h || normal_rgb.type != PixelType::U8 ||
      normal_rgb.channels != 3 || normal_rgb.width != w || normal_rgb.height != h)
    throw std::runtime_error("MoGe maps differ from supervision grid in BuildPostMogeDriftGrid");
  const bool use_allowed = !allowed.Empty();
  if (use_allowed &&
      (allowed.type != PixelType::U8 || allowed.channels != 1 || allowed.width != w ||
       allowed.height != h))
    throw std::runtime_error("Allowed mask differs from supervision grid in BuildPostMogeDriftGrid");

  const bool rolling = omega && !omega->isZero();
  std::vector<Eigen::Matrix3d> r_neg;
  if (rolling) {
    const int axis_len = axis ? h : w;
    r_neg.resize(size_t(axis_len));
    for (int c = 0; c < axis_len; ++c) {
      const double s = (c + 0.5 - 0.5 * axis_len) / axis_len;
      r_neg[size_t(c)] = RodriguesMatrix(-s * (*omega));
    }
  }
  const Eigen::Matrix3d r_wc = pose.Rotation().toRotationMatrix().transpose();
  const Eigen::Vector3d cam_center = pose.Center();
  Image out = Image::Create(w, h, 1, PixelType::U8, true);
  bool any_hit = false;

  for (int y = 0; y < h; ++y) {
    const float* md_row = metric_depth.Row<float>(y);
    const uint8_t* n_row = normal_rgb.Row<uint8_t>(y);
    const uint8_t* allow_row = use_allowed ? allowed.Row<uint8_t>(y) : nullptr;
    const float* ray_row = lens.rays.Row<float>(y);
    uint8_t* dst = out.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      if (allow_row && !allow_row[x])
        continue;
      const float md = md_row[x];
      if (!(md > float(OrientedDriftGrid::kMinLasDepthM)) || !std::isfinite(md))
        continue;
      const uint8_t* bgr = n_row + 3 * x;
      if (!(bgr[0] | bgr[1] | bgr[2]))
        continue;
      const float* r_cv = ray_row + 3 * x;
      if (r_cv[0] == 0.f && r_cv[1] == 0.f && r_cv[2] == 0.f)
        continue;
      const int line = axis ? y : x;
      Eigen::Vector3d r_ref(r_cv[0], r_cv[1], r_cv[2]);
      if (rolling)
        r_ref = (r_neg[size_t(line)] * r_ref).normalized();
      const Eigen::Vector3d dw = r_wc * r_ref;
      const Eigen::Vector3d x_moge = cam_center + double(md) * dw;

      // normal_rgb is stored in BGR byte order for PNG RGB: rgb[2]=nx, rgb[1]=ny, rgb[0]=nz.
      const Eigen::Vector3d n_cam(double(bgr[2]) / 127.5 - 1.0, double(bgr[1]) / 127.5 - 1.0,
                                  double(bgr[0]) / 127.5 - 1.0);
      const Eigen::Vector3d n_ref = rolling ? (r_neg[size_t(line)] * n_cam).eval() : n_cam;
      if (drift.IsDrifted(x_moge, r_wc * n_ref)) {
        dst[x] = 255;
        any_hit = true;
      }
    }
  }
  if (!any_hit)
    return {};
  return out;
}
}  // namespace geosun
