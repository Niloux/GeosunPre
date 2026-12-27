#include "sfm/sfm_internal.h"
#include "io/cache.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

namespace geosun {
namespace {
struct ImageFeatures {
  static constexpr int CellSize = 16;
  std::vector<Eigen::Vector2d> pixels;
  std::vector<float> descriptors;
  int grid_w = 1, grid_h = 1;
  std::vector<std::vector<uint32_t>> cells;

  const float* Descriptor(uint32_t old_feat) const {
    return descriptors.data() + size_t(old_feat) * 256;
  }

  static ImageFeatures Load(const fs::path& work, const Camera& cam, uint32_t id) {
    FeatureSet fs = ReadFeatures(FeaturePath(work, id));
    ImageFeatures entry;
    entry.grid_w = std::max(1, (cam.width + CellSize - 1) / CellSize);
    entry.grid_h = std::max(1, (cam.height + CellSize - 1) / CellSize);
    entry.cells.resize(size_t(entry.grid_w) * size_t(entry.grid_h));
    const size_t n = fs.pixels.size();
    entry.pixels.resize(n);
    entry.descriptors = std::move(fs.descriptors);
    for (size_t k = 0; k < n; ++k) {
      const double px = fs.pixels[k][0], py = fs.pixels[k][1];
      entry.pixels[k] = {px, py};
      const int cx = std::clamp(int(px) / CellSize, 0, entry.grid_w - 1);
      const int cy = std::clamp(int(py) / CellSize, 0, entry.grid_h - 1);
      entry.cells[size_t(cy) * size_t(entry.grid_w) + size_t(cx)].push_back(uint32_t(k));
      float* d = entry.descriptors.data() + k * 256;
      float sq = 0.f;
      for (int j = 0; j < 256; ++j)
        sq += d[j] * d[j];
      if (sq > 1e-12f) {
        const float inv = 1.f / std::sqrt(sq);
        for (int j = 0; j < 256; ++j)
          d[j] *= inv;
      }
    }
    return entry;
  }
};

// Single-pass linear accumulator that builds quantized int16 mean descriptors per 3D point,
// avoiding any random disk I/O or LRU cache thrashing during guided 2D-3D matching.
class PointDescriptors {
  std::vector<int16_t> data_;
  std::vector<uint8_t> valid_;

 public:
  PointDescriptors(const fs::path& work, const Reconstruction& m,
                   const FeatureCompaction& compaction) {
    const size_t n_pts = m.points.size();
    valid_.assign(n_pts, 0);
    if (!n_pts)
      return;
    std::vector<uint32_t> active_imgs;
    active_imgs.reserve(m.images.size());
    for (uint32_t img = 0; img < uint32_t(m.images.size()); ++img) {
      if (!m.images[img].registered)
        continue;
      const auto& pt_refs = m.images[img].points;
      const bool any_point = std::any_of(pt_refs.begin(), pt_refs.end(), [&](uint64_t pid) {
        return pid != NoPoint && pid < n_pts && !m.points[pid].track.empty();
      });
      if (any_point)
        active_imgs.push_back(img);
    }
    const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
    std::vector<float> sum_descs(n_pts * 256, 0.f);
    // Load feature files in parallel batches, then accumulate sequentially in ascending image order
    // so floating-point summation is strictly deterministic while hiding disk I/O latency.
    constexpr size_t kBatch = 32;
    std::vector<FeatureSet> batch_fs;
    for (size_t base = 0; base < active_imgs.size(); base += kBatch) {
      const size_t count = std::min(kBatch, active_imgs.size() - base);
      batch_fs.resize(count);
      ParallelFor(count, workers, 1, [&](size_t k) {
        batch_fs[k] = ReadFeatures(FeaturePath(work, active_imgs[base + k]));
      });
      for (size_t k = 0; k < count; ++k) {
        const uint32_t img = active_imgs[base + k];
        const auto& pt_refs = m.images[img].points;
        const auto& fs = batch_fs[k];
        for (size_t cf = 0; cf < pt_refs.size(); ++cf) {
          const uint64_t pid = pt_refs[cf];
          if (pid == NoPoint || pid >= n_pts || m.points[pid].track.empty())
            continue;
          const uint32_t old_f = compaction.new_to_old[img][cf];
          const float* src = fs.descriptors.data() + size_t(old_f) * 256;
          float sq = 0.f;
          for (int j = 0; j < 256; ++j)
            sq += src[j] * src[j];
          if (sq <= 1e-12f)
            continue;
          const float inv = 1.f / std::sqrt(sq);
          float* dst = sum_descs.data() + size_t(pid) * 256;
          for (int j = 0; j < 256; ++j)
            dst[j] += src[j] * inv;
          valid_[pid] = 1;
        }
      }
      batch_fs.clear();
    }
    data_.assign(n_pts * 256, 0);
    ParallelFor(n_pts, workers, 4096, [&](size_t pid) {
      if (!valid_[pid])
        return;
      const float* src = sum_descs.data() + pid * 256;
      float sq = 0.f;
      for (int j = 0; j < 256; ++j)
        sq += src[j] * src[j];
      if (sq <= 1e-12f) {
        valid_[pid] = 0;
        return;
      }
      const float scale = 32767.f / std::sqrt(sq);
      int16_t* dst = data_.data() + pid * 256;
      for (int j = 0; j < 256; ++j) {
        const long q = std::lround(src[j] * scale);
        dst[j] = int16_t(std::clamp(q, -32767L, 32767L));
      }
    });
  }

  float Cosine(uint64_t pid, const float* unit_desc) const {
    if (pid >= valid_.size() || !valid_[pid])
      return -1.f;
    const int16_t* q = data_.data() + size_t(pid) * 256;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int i = 0; i < 256; i += 4) {
      s0 += float(q[i + 0]) * unit_desc[i + 0];
      s1 += float(q[i + 1]) * unit_desc[i + 1];
      s2 += float(q[i + 2]) * unit_desc[i + 2];
      s3 += float(q[i + 3]) * unit_desc[i + 3];
    }
    return ((s0 + s1) + (s2 + s3)) * (1.f / 32767.f);
  }
};

struct GuidedMatch {
  uint32_t old_feat = 0;
  uint64_t pid = NoPoint;
  float cos = -1.f;
  double err = 0.;
};

struct GuidedMatchConfig {
  double search_px = 4.5;
  double min_parallax_cos = std::cos(1.5 * Pi / 180.0);
  float min_cos = 0.78f;
  float margin_cos = 0.04f;
  float high_cos = 0.90f;
  double high_err = 2.0;
  bool require_parallax = true;
  bool skip_assigned = true;
};

// Shared geometry-guided 2D-3D projection and descriptor matcher over the uncompacted feature set.
std::vector<GuidedMatch> FindGuidedMatches(
    const fs::path& work, const Reconstruction& model, const FeatureCompaction& compaction,
    const PointDescriptors& pt_descs, const std::vector<Eigen::Vector3d>& centers,
    const std::vector<uint64_t>& candidate_pids, uint32_t u, const Pose& pose_u,
    const GuidedMatchConfig& cfg, const ImageFeatures* preloaded_u = nullptr, int workers = 1) {
  std::vector<GuidedMatch> proposals;
  if (candidate_pids.empty())
    return proposals;
  const auto& cam = model.cameras[model.images[u].camera];
  const double radius_sq = cam.Radius() * cam.Radius();
  const Eigen::Matrix3d R_u = pose_u.Rotation().toRotationMatrix();
  const Eigen::Vector3d t_u = pose_u.Translation();
  const Eigen::Vector3d center_u = -(R_u.transpose() * t_u);
  ImageFeatures owned_u;
  if (!preloaded_u)
    owned_u = ImageFeatures::Load(work, cam, u);
  const ImageFeatures& fd_u = preloaded_u ? *preloaded_u : owned_u;
  const int cell_rad = int(std::ceil(cfg.search_px / ImageFeatures::CellSize));
  const double max_err_sq = cfg.search_px * cfg.search_px;

  auto run_range = [&](size_t begin, size_t end, std::vector<GuidedMatch>& out) {
    std::vector<std::pair<uint32_t, double>> spatial_hits;
    for (size_t ci = begin; ci < end; ++ci) {
      const uint64_t pid = candidate_pids[ci];
      const auto& pt = model.points[pid];
      if (pt.track.empty())
        continue;
      const Eigen::Vector3d diff_u = pt.xyz - center_u;
      const double dist_sq = diff_u.squaredNorm();
      if (dist_sq < 0.15 * 0.15 || dist_sq > 60.0 * 60.0)
        continue;
      const Eigen::Vector3d v = R_u * pt.xyz + t_u;
      if (v.z() <= 0.15)
        continue;
      const Eigen::Vector2d px_pred = cam.Project(v);
      if (px_pred.x() < 0. || px_pred.y() < 0. || px_pred.x() >= cam.width ||
          px_pred.y() >= cam.height)
        continue;
      const double dx_r = (px_pred.x() - cam.params[2]) / cam.params[0];
      const double dy_r = (px_pred.y() - cam.params[3]) / cam.params[1];
      if (dx_r * dx_r + dy_r * dy_r > radius_sq)
        continue;

      if (cfg.require_parallax) {
        const Eigen::Vector3d dir_u = diff_u / std::sqrt(dist_sq);
        bool parallax_ok = false;
        for (const auto& o : pt.track) {
          const Eigen::Vector3d d_o = pt.xyz - centers[o.image];
          const double d_len = d_o.norm();
          if (d_len > 1e-6 && dir_u.dot(d_o / d_len) <= cfg.min_parallax_cos) {
            parallax_ok = true;
            break;
          }
        }
        if (!parallax_ok)
          continue;
      }

      const int cx = int(px_pred.x()) / ImageFeatures::CellSize;
      const int cy = int(px_pred.y()) / ImageFeatures::CellSize;
      spatial_hits.clear();
      for (int dy = -cell_rad; dy <= cell_rad; ++dy) {
        const int gy = cy + dy;
        if (gy < 0 || gy >= fd_u.grid_h)
          continue;
        for (int dx = -cell_rad; dx <= cell_rad; ++dx) {
          const int gx = cx + dx;
          if (gx < 0 || gx >= fd_u.grid_w)
            continue;
          for (const uint32_t old_fu :
               fd_u.cells[size_t(gy) * size_t(fd_u.grid_w) + size_t(gx)]) {
            if (cfg.skip_assigned) {
              const uint32_t cf = compaction.old_to_new[u][old_fu];
              if (cf != UINT32_MAX && model.images[u].points[cf] != NoPoint)
                continue;
            }
            const double err_sq = (fd_u.pixels[old_fu] - px_pred).squaredNorm();
            if (err_sq <= max_err_sq)
              spatial_hits.emplace_back(old_fu, err_sq);
          }
        }
      }
      if (spatial_hits.empty())
        continue;

      float best_cos = -1.f, second_cos = -1.f;
      uint32_t best_fu = UINT32_MAX;
      double best_err = cfg.search_px + 1.0;
      for (const auto& [old_fu, err_sq] : spatial_hits) {
        const float c = pt_descs.Cosine(pid, fd_u.Descriptor(old_fu));
        if (c > best_cos) {
          second_cos = best_cos;
          best_cos = c;
          best_fu = old_fu;
          best_err = std::sqrt(err_sq);
        } else if (c > second_cos) {
          second_cos = c;
        }
      }
      if (best_fu == UINT32_MAX || best_cos < cfg.min_cos)
        continue;
      if (second_cos >= best_cos - cfg.margin_cos &&
          !(best_cos >= cfg.high_cos && best_err <= cfg.high_err))
        continue;
      out.push_back({best_fu, pid, best_cos, best_err});
    }
  };

  constexpr size_t kChunk = 512;
  if (workers <= 1 || candidate_pids.size() < 2 * kChunk) {
    run_range(0, candidate_pids.size(), proposals);
    return proposals;
  }
  const size_t n_chunks = (candidate_pids.size() + kChunk - 1) / kChunk;
  std::vector<std::vector<GuidedMatch>> chunk_out(n_chunks);
  ParallelFor(n_chunks, workers, 1, [&](size_t c) {
    const size_t b = c * kChunk;
    const size_t e = std::min(candidate_pids.size(), b + kChunk);
    run_range(b, e, chunk_out[c]);
  });
  size_t total = 0;
  for (const auto& v : chunk_out)
    total += v.size();
  proposals.reserve(total);
  for (auto& v : chunk_out)
    proposals.insert(proposals.end(), v.begin(), v.end());
  return proposals;
}

std::vector<Eigen::Vector3d> RegisteredCenters(const Reconstruction& model) {
  std::vector<Eigen::Vector3d> centers(model.images.size(), Eigen::Vector3d::Zero());
  for (size_t id = 0; id < model.images.size(); ++id)
    if (model.images[id].registered)
      centers[id] = model.images[id].pose.Center();
  return centers;
}

// Rescues both-lens stalled exposures via IMU orientation + navigation position priors and
// wide-window 2D-3D guided matching over the full uncompacted feature set.
}  // namespace

size_t GuidedRegisterStalled(const fs::path& work, const Scene& scene, Reconstruction& m,
                             const std::vector<Pair>& pairs,
                             const std::vector<std::vector<size_t>>& adjacency,
                             const std::vector<Eigen::Vector3d>& positions,
                             const ImuPriorContext& imu, FeatureCompaction& compaction,
                             FeatureColors& colors, Tracks& graph, std::vector<uint64_t>& points,
                             std::set<uint32_t>& recent, size_t& attempted_images) {
  if (!imu.available)
    return 0;
  const uint32_t n = uint32_t(m.images.size());
  std::vector<uint32_t> targets;
  for (uint32_t id = 0; id < n; ++id) {
    if (m.images[id].registered)
      continue;
    const uint32_t cam_id = scene.images[id].camera;
    if (!imu.verified[cam_id] || imu.source[cam_id] != "navigation")
      continue;
    if (compaction.original_pixels[id].size() < 32)
      continue;
    targets.push_back(id);
  }
  if (targets.empty())
    return 0;

  const PointDescriptors pt_descs(work, m, compaction);
  auto centers = RegisteredCenters(m);
  GuidedMatchConfig cfg;
  cfg.search_px = 24.0;
  cfg.min_cos = 0.76f;
  cfg.margin_cos = 0.04f;
  cfg.high_cos = 0.88f;
  cfg.high_err = 4.0;
  cfg.require_parallax = true;
  cfg.skip_assigned = false;

  size_t registered_now = 0;
  std::vector<uint8_t> pid_seen(m.points.size(), 0);
  std::vector<uint64_t> candidate_pids;

  for (const uint32_t id : targets) {
    const uint32_t cam_id = scene.images[id].camera;
    ++attempted_images;

    const Eigen::Matrix3d R_pred =
        imu.boresight[cam_id] * imu.body_rotation[id].conjugate().toRotationMatrix();
    const Eigen::Vector3d& C_pred = positions[id];
    const double t_id = ExposureTime(scene.images[id]);

    // Estimate local SfM-vs-prior offset from nearby registered images for both 2D-3D projection
    // screening and the relative NavigationGate center passed to SolvePnPKnownRotation.
    std::array<std::vector<double>, 3> dv_axes, dr_axes;
    for (uint32_t v = 0; v < n; ++v) {
      if (!m.images[v].registered || v >= positions.size() || !positions[v].allFinite())
        continue;
      if ((centers[v] - C_pred).squaredNorm() > 144.0 &&
          std::abs(ExposureTime(scene.images[v]) - t_id) > 12.0)
        continue;
      const Eigen::Vector3d dv = centers[v] - positions[v];
      if (dv.norm() <= 5.0) {
        for (int k = 0; k < 3; ++k)
          dv_axes[k].push_back(dv[k]);
      }
      if (scene.images[v].camera == cam_id && imu.body_rotation[v].coeffs().allFinite()) {
        const Eigen::Matrix3d R_imu_v =
            imu.boresight[cam_id] * imu.body_rotation[v].conjugate().toRotationMatrix();
        const Eigen::AngleAxisd aa(m.images[v].pose.Rotation().toRotationMatrix() *
                                   R_imu_v.transpose());
        if (aa.angle() <= 5.0 * Pi / 180.0) {
          const Eigen::Vector3d dr = aa.angle() * aa.axis();
          for (int k = 0; k < 3; ++k)
            dr_axes[k].push_back(dr[k]);
        }
      }
    }
    auto median_vec = [](std::array<std::vector<double>, 3>& axes) {
      Eigen::Vector3d out = Eigen::Vector3d::Zero();
      for (int k = 0; k < 3; ++k) {
        auto& a = axes[k];
        const size_t mid = a.size() / 2;
        std::nth_element(a.begin(), a.begin() + std::ptrdiff_t(mid), a.end());
        out[k] = a[mid];
      }
      return out;
    };
    Eigen::Vector3d C_screen = C_pred;
    if (!dv_axes[0].empty()) {
      Eigen::Vector3d delta_C = median_vec(dv_axes);
      const double n_dc = delta_C.norm();
      if (n_dc > 5.0)
        delta_C *= (5.0 / n_dc);
      C_screen += delta_C;
    }
    Eigen::Matrix3d R_screen = R_pred;
    if (dr_axes[0].size() >= 3) {
      Eigen::Vector3d delta_r = median_vec(dr_axes);
      const double ang = delta_r.norm();
      if (ang > 1e-12) {
        const double clamped = std::min(ang, 3.0 * Pi / 180.0);
        R_screen = Eigen::AngleAxisd(clamped, delta_r / ang).toRotationMatrix() * R_pred;
      }
    }
    Pose P_pred;
    P_pred.Set(Eigen::Quaterniond(R_screen), -(R_screen * C_screen));

    candidate_pids.clear();
    if (pid_seen.size() < m.points.size())
      pid_seen.resize(m.points.size(), 0);
    for (uint32_t v = 0; v < n; ++v) {
      if (!m.images[v].registered)
        continue;
      if ((centers[v] - C_screen).squaredNorm() > 144.0 &&
          std::abs(ExposureTime(scene.images[v]) - t_id) > 12.0)
        continue;
      for (const uint64_t pid : m.images[v].points) {
        if (pid == NoPoint || pid >= m.points.size() || pid >= pid_seen.size() || pid_seen[pid] ||
            m.points[pid].track.empty())
          continue;
        pid_seen[pid] = 1;
        candidate_pids.push_back(pid);
      }
    }
    for (const uint64_t pid : candidate_pids)
      pid_seen[pid] = 0;
    if (candidate_pids.empty())
      continue;

    auto proposals =
        FindGuidedMatches(work, m, compaction, pt_descs, centers, candidate_pids, id, P_pred, cfg);
    std::sort(proposals.begin(), proposals.end(), [](const GuidedMatch& a, const GuidedMatch& b) {
      if (a.cos != b.cos)
        return a.cos > b.cos;
      if (a.err != b.err)
        return a.err < b.err;
      if (a.pid != b.pid)
        return a.pid < b.pid;
      return a.old_feat < b.old_feat;
    });

    std::vector<Eigen::Vector3d> arch_xyz;
    std::vector<uint32_t> arch_feat;
    std::vector<uint64_t> arch_pid;
    Correspondences(m, pairs, adjacency[id], id, &arch_xyz, &arch_feat, &arch_pid);

    std::set<uint32_t> used_old_feat;
    std::set<uint64_t> used_pid;
    std::vector<Eigen::Vector3d> xyz;
    std::vector<uint32_t> old_features;
    std::vector<uint64_t> identities;

    for (size_t i = 0; i < arch_feat.size(); ++i) {
      const uint32_t old_f = compaction.new_to_old[id][arch_feat[i]];
      if (used_old_feat.insert(old_f).second && used_pid.insert(arch_pid[i]).second) {
        xyz.push_back(arch_xyz[i]);
        old_features.push_back(old_f);
        identities.push_back(arch_pid[i]);
      }
    }
    for (const auto& gm : proposals) {
      if (!used_old_feat.insert(gm.old_feat).second)
        continue;
      if (!used_pid.insert(gm.pid).second) {
        used_old_feat.erase(gm.old_feat);
        continue;
      }
      const auto& p = m.points[gm.pid].xyz;
      xyz.push_back(p);
      old_features.push_back(gm.old_feat);
      identities.push_back(gm.pid);
    }

    const auto& cam = m.cameras[cam_id];
    ModelImage trial_image;
    trial_image.camera = cam_id;
    trial_image.pixels = compaction.original_pixels[id];
    Pose known_pose;
    if (!SolvePnPKnownRotation(cam, trial_image, xyz, old_features, R_screen, &C_screen, id,
                               known_pose))
      continue;

    auto& image = m.images[id];
    image.pose = known_pose;
    image.registered = true;
    centers[id] = known_pose.Center();
    recent.insert(id);
    size_t attached = 0;
    for (size_t i = 0; i < xyz.size(); ++i) {
      const auto v = known_pose.Apply(m.points[identities[i]].xyz);
      if (v.z() > 1e-4 && (cam.Project(v) - trial_image.pixels[old_features[i]]).norm() <= 6.0) {
        const uint32_t cf =
            compaction.EnsureFeature(m, colors, graph.lookup, id, old_features[i]);
        m.points[identities[i]].track.push_back({id, cf});
        image.points[cf] = identities[i];
        ++attached;
      }
    }
    std::set<uint32_t> touched;
    for (uint32_t track : graph.lookup[id])
      if (track != UINT32_MAX)
        touched.insert(track);
    for (uint32_t track : touched)
      AddPoint(m, graph.tracks[track], points[track], false, MinMetricRangeM);
    ++registered_now;
    Log("Guided rescue registered " + scene.images[id].name + " (" + std::to_string(attached) +
        " obs)");
  }
  return registered_now;
}

Json GuidedDensifyTracks(const fs::path& work, Reconstruction& m, const std::vector<Pair>& pairs,
                         const std::vector<std::vector<size_t>>& adjacency,
                         FeatureCompaction& compaction, FeatureColors& colors, Tracks& graph,
                         double min_range) {
  const auto started = Clock::now();
  Log("Guided densify: building point descriptors...");
  const PointDescriptors pt_descs(work, m, compaction);
  const uint32_t n = uint32_t(m.images.size());
  const auto centers = RegisteredCenters(m);

  GuidedMatchConfig cfg;
  cfg.search_px = 4.5;
  cfg.min_cos = 0.78f;
  cfg.margin_cos = 0.04f;
  cfg.high_cos = 0.90f;
  cfg.high_err = 2.0;
  cfg.require_parallax = true;
  cfg.skip_assigned = true;

  std::vector<uint8_t> pid_seen(m.points.size(), 0);
  std::vector<uint64_t> candidate_pids;
  std::set<uint64_t> touched_points;
  size_t added_observations = 0;
  size_t restored_features = 0;

  struct CellKey {
    int x, y, z;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const {
      const uint64_t h = uint64_t(uint32_t(k.x)) * 73856093ULL ^
                         uint64_t(uint32_t(k.y)) * 19349663ULL ^
                         uint64_t(uint32_t(k.z)) * 83492791ULL;
      return size_t(h ^ (h >> 33));
    }
  };
  constexpr double kSpatialCell = 8.0;
  auto cell_of = [&](const Eigen::Vector3d& p) -> CellKey {
    return {int(std::floor(p.x() / kSpatialCell)), int(std::floor(p.y() / kSpatialCell)),
            int(std::floor(p.z() / kSpatialCell))};
  };
  std::unordered_map<CellKey, std::vector<uint32_t>, CellHash> center_grid;
  std::vector<uint32_t> reg_order;
  reg_order.reserve(n);
  for (uint32_t u = 0; u < n; ++u) {
    if (!m.images[u].registered)
      continue;
    reg_order.push_back(u);
    center_grid[cell_of(centers[u])].push_back(u);
  }

  // Bounded background prefetch pool for ImageFeatures::Load (hides disk I/O + L2 normalization).
  const int prefetch_threads =
      std::clamp(int(std::thread::hardware_concurrency()) / 2, 2, 8);
  const size_t max_in_flight = std::max<size_t>(8, size_t(prefetch_threads) * 2);
  std::vector<ImageFeatures> prefetched(max_in_flight);
  std::vector<uint8_t> prefetched_ready(max_in_flight, 0);
  size_t next_load = 0, next_take = 0;
  bool stopping = false;
  std::exception_ptr load_err;
  std::mutex load_mu;
  std::condition_variable cv_load, cv_ready;
  std::vector<std::thread> loaders;
  loaders.reserve(size_t(prefetch_threads));
  for (int t = 0; t < prefetch_threads; ++t) {
    loaders.emplace_back([&] {
      for (;;) {
        size_t idx = 0;
        {
          std::unique_lock<std::mutex> lock(load_mu);
          cv_load.wait(lock, [&] {
            return stopping || load_err != nullptr ||
                   (next_load < reg_order.size() && next_load < next_take + max_in_flight);
          });
          if (stopping || load_err != nullptr || next_load >= reg_order.size())
            return;
          idx = next_load++;
        }
        try {
          const uint32_t u = reg_order[idx];
          ImageFeatures feat = ImageFeatures::Load(work, m.cameras[m.images[u].camera], u);
          std::lock_guard<std::mutex> lock(load_mu);
          prefetched[idx % max_in_flight] = std::move(feat);
          prefetched_ready[idx % max_in_flight] = 1;
        } catch (...) {
          std::lock_guard<std::mutex> lock(load_mu);
          if (!load_err)
            load_err = std::current_exception();
        }
        cv_ready.notify_all();
        cv_load.notify_all();
      }
    });
  }
  struct LoaderGuard {
    std::mutex& mu;
    std::condition_variable& cv;
    bool& stopping;
    std::vector<std::thread>& threads;
    ~LoaderGuard() {
      {
        std::lock_guard<std::mutex> lock(mu);
        stopping = true;
      }
      cv.notify_all();
      for (auto& t : threads)
        if (t.joinable())
          t.join();
    }
  } loader_guard{load_mu, cv_load, stopping, loaders};

  const int match_workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  for (size_t ridx = 0; ridx < reg_order.size(); ++ridx) {
    const uint32_t u = reg_order[ridx];
    ImageFeatures fd_u;
    {
      std::unique_lock<std::mutex> lock(load_mu);
      const size_t slot = ridx % max_in_flight;
      cv_ready.wait(lock, [&] { return prefetched_ready[slot] != 0 || load_err != nullptr; });
      if (load_err)
        std::rethrow_exception(load_err);
      fd_u = std::move(prefetched[slot]);
      prefetched[slot] = {};
      prefetched_ready[slot] = 0;
      next_take = ridx + 1;
    }
    cv_load.notify_all();

    std::vector<uint32_t> neighbors;
    for (const size_t pidx : adjacency[u]) {
      const uint32_t nbr = pairs[pidx].a == u ? pairs[pidx].b : pairs[pidx].a;
      if (m.images[nbr].registered)
        neighbors.push_back(nbr);
    }
    std::vector<std::pair<double, uint32_t>> near_spatial;
    const CellKey ck = cell_of(centers[u]);
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const auto it = center_grid.find({ck.x + dx, ck.y + dy, ck.z + dz});
          if (it == center_grid.end())
            continue;
          for (const uint32_t v : it->second) {
            if (v == u)
              continue;
            const double d2 = (centers[v] - centers[u]).squaredNorm();
            if (d2 <= 64.0)
              near_spatial.emplace_back(d2, v);
          }
        }
    std::sort(near_spatial.begin(), near_spatial.end());
    for (size_t i = 0; i < std::min<size_t>(16, near_spatial.size()); ++i)
      neighbors.push_back(near_spatial[i].second);
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());

    candidate_pids.clear();
    for (const uint32_t v : neighbors) {
      for (const uint64_t pid : m.images[v].points) {
        if (pid == NoPoint || pid >= m.points.size() || pid_seen[pid])
          continue;
        pid_seen[pid] = 1;
        const auto& pt = m.points[pid];
        if (pt.track.size() < 2)
          continue;
        bool in_u = false;
        for (const auto& o : pt.track)
          if (o.image == u) {
            in_u = true;
            break;
          }
        if (!in_u)
          candidate_pids.push_back(pid);
      }
    }
    for (const uint32_t v : neighbors)
      for (const uint64_t pid : m.images[v].points)
        if (pid != NoPoint && pid < pid_seen.size())
          pid_seen[pid] = 0;
    if (candidate_pids.empty())
      continue;

    auto proposals = FindGuidedMatches(work, m, compaction, pt_descs, centers, candidate_pids, u,
                                       m.images[u].pose, cfg, &fd_u, match_workers);
    std::sort(proposals.begin(), proposals.end(), [](const GuidedMatch& a, const GuidedMatch& b) {
      if (a.cos != b.cos)
        return a.cos > b.cos;
      if (a.err != b.err)
        return a.err < b.err;
      if (a.pid != b.pid)
        return a.pid < b.pid;
      return a.old_feat < b.old_feat;
    });

    // Deduplicate to strictly disjoint (old_feat, pid) proposals, pre-ensure features in deterministic
    // order, refine & verify all disjoint tracks in parallel, then commit in deterministic order.
    struct PendingRefine {
      uint32_t old_feat = 0;
      uint32_t cf = 0;
      uint32_t prev_new = UINT32_MAX;
      uint64_t pid = NoPoint;
      Eigen::Vector3d candidate_xyz = Eigen::Vector3d::Zero();
      bool ok = false;
    };
    std::set<uint32_t> used_old_feat;
    std::set<uint64_t> used_pid;
    std::vector<PendingRefine> batch;
    batch.reserve(proposals.size());
    for (const auto& gm : proposals) {
      if (!used_old_feat.insert(gm.old_feat).second)
        continue;
      if (!used_pid.insert(gm.pid).second)
        continue;
      const auto& pt = m.points[gm.pid];
      bool already_in_u = false;
      for (const auto& o : pt.track)
        if (o.image == u) {
          already_in_u = true;
          break;
        }
      if (already_in_u)
        continue;
      const uint32_t prev_new = compaction.old_to_new[u][gm.old_feat];
      if (prev_new != UINT32_MAX && m.images[u].points[prev_new] != NoPoint)
        continue;
      const uint32_t cf =
          compaction.EnsureFeature(m, colors, graph.lookup, u, gm.old_feat);
      batch.push_back({gm.old_feat, cf, prev_new, gm.pid, pt.xyz, false});
    }
    if (!batch.empty()) {
      ParallelFor(batch.size(), match_workers, 8, [&](size_t bi) {
        auto& item = batch[bi];
        std::vector<Observation> trial_track = m.points[item.pid].track;
        trial_track.push_back({u, item.cf});
        Eigen::Vector3d cand = item.candidate_xyz;
        bool all_ok = true;
        try {
          RefinePoint(m, trial_track, cand);
        } catch (const std::runtime_error&) {
          all_ok = false;
        }
        if (all_ok)
          all_ok = cand.allFinite();
        if (all_ok) {
          for (const auto& o : trial_track) {
            const auto& img_o = m.images[o.image];
            const auto v = img_o.pose.Apply(cand);
            if (v.z() <= 1e-4 || (min_range > 0.0 && v.norm() < min_range) ||
                (m.cameras[img_o.camera].Project(v) - img_o.pixels[o.feature]).norm() > 4.0) {
              all_ok = false;
              break;
            }
          }
        }
        item.candidate_xyz = cand;
        item.ok = all_ok;
      });
      for (const auto& item : batch) {
        if (item.ok) {
          auto& pt = m.points[item.pid];
          pt.track.push_back({u, item.cf});
          pt.xyz = item.candidate_xyz;
          m.images[u].points[item.cf] = item.pid;
          touched_points.insert(item.pid);
          ++added_observations;
          if (item.prev_new == UINT32_MAX)
            ++restored_features;
        }
      }
      // Roll back trailing rejected newly-restored features if any remain unused at the tail.
      while (!batch.empty()) {
        const auto& last = batch.back();
        if (!last.ok && last.prev_new == UINT32_MAX &&
            last.cf + 1 == compaction.new_to_old[u].size() &&
            m.images[u].points[last.cf] == NoPoint) {
          compaction.old_to_new[u][last.old_feat] = UINT32_MAX;
          compaction.new_to_old[u].pop_back();
          m.images[u].pixels.pop_back();
          m.images[u].points.pop_back();
          colors[u].pop_back();
          if (u < graph.lookup.size() && !graph.lookup[u].empty())
            graph.lookup[u].pop_back();
          batch.pop_back();
        } else {
          break;
        }
      }
    }
  }
  m.Filter(6., .5, 0, nullptr, min_range);
  Log("Guided densify: +" + std::to_string(added_observations) + " obs on " +
      std::to_string(touched_points.size()) + " pts (restored " +
      std::to_string(restored_features) + " features, " +
      std::to_string(Seconds(started)) + " s)");
  return {{"added_observations", added_observations},
          {"touched_points", touched_points.size()},
          {"restored_features", restored_features},
          {"seconds", Seconds(started)}};
}

}  // namespace geosun
