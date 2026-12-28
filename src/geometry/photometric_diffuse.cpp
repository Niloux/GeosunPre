#include "geometry/photometric_internal.h"
#include "io/cache.h"
#include "io/init_shards.h"
#include "io/las.h"
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace geosun {
namespace {
using photometric_internal::ViewCellHash;
using photometric_internal::ViewCellKey;

constexpr char kDiffuseMagic[4] = {'G', 'S', 'D', 'V'};
constexpr uint32_t kDiffuseVersion = 2;

struct LoadedDiffuseGrid {
  int32_t width = 0, height = 0;
  double scale_x = 1.0, scale_y = 1.0;
};

struct LoadedDiffuseView {
  uint32_t image_id = 0, camera_id = 0;
  int32_t width = 0, height = 0;
  Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
  Eigen::Vector3d trans = Eigen::Vector3d::Zero();
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Vector3d fwd = Eigen::Vector3d::UnitZ();
  std::vector<uint16_t> depth_mm;
  std::vector<uint8_t> weight;
  std::vector<uint8_t> srgb;
};

inline float DepthMeters(uint16_t mm) { return float(mm) * 0.001f; }

const std::array<float, 256>& SrgbLut() {
  static const std::array<float, 256> lut = []() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const float c = float(i) / 255.0f;
      t[size_t(i)] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    return t;
  }();
  return lut;
}

uint8_t LinToSrgbU8(float lin) {
  static constexpr int kLinLutSize = 16384;
  static const std::array<uint8_t, kLinLutSize + 1> kLut = []() {
    std::array<uint8_t, kLinLutSize + 1> t{};
    for (int i = 0; i <= kLinLutSize; ++i) {
      const float x = float(i) / float(kLinLutSize);
      const float s =
          x <= 0.0031308f ? x * 12.92f : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
      t[size_t(i)] = uint8_t(std::clamp(int(std::lround(s * 255.0f)), 0, 255));
    }
    return t;
  }();
  const float c = std::clamp(lin, 0.0f, 1.0f);
  return kLut[size_t(c * float(kLinLutSize) + 0.5f)];
}

bool ProjectPointToDiffuseView(const Reconstruction& model, const ShutterMotion* motion,
                               const LoadedDiffuseGrid& grid, const LoadedDiffuseView& view,
                               const Eigen::Vector3d& world, double& out_u, double& out_v,
                               double& out_dist, double& out_cos) {
  const uint32_t cid = view.camera_id;
  const Camera& cam = model.cameras[cid];
  const Eigen::Vector3d v = view.rot * world + view.trans;
  Eigen::Vector3d p = v;
  Eigen::Vector2d px;
  if (motion) {
    double s = 0.0;
    for (int it = 0; it < 2; ++it) {
      p = motion->Apply(view.image_id, cid, s, v);
      if (p.norm() <= 0.25)
        return false;
      px = cam.Project(p);
      s = motion->Fraction(cam, px);
    }
    p = motion->Apply(view.image_id, cid, s, v);
  }
  const double dist = p.norm();
  if (dist <= 0.25 || dist > 51.0)
    return false;
  const double cos_theta = p.z() / dist;
  const double theta = std::acos(std::clamp(cos_theta, -1.0, 1.0));
  if (theta >= 79.0 * Pi / 180.0)
    return false;
  px = cam.Project(p);
  out_u = px.x() * grid.scale_x - 0.5;
  out_v = px.y() * grid.scale_y - 0.5;
  if (out_u < 1.5 || out_u >= double(grid.width) - 2.5 || out_v < 1.5 ||
      out_v >= double(grid.height) - 2.5)
    return false;
  out_dist = dist;
  out_cos = std::max(0.05, cos_theta);
  return true;
}
struct DiffuseContext {
  std::array<LoadedDiffuseGrid, 2> grids{};
  std::array<std::vector<Eigen::Vector3d>, 2> cam_rays;
  std::array<std::vector<uint8_t>, 2> cam_ray_valid;
  std::vector<LoadedDiffuseView> views;
  std::unordered_map<ViewCellKey, std::vector<uint32_t>, ViewCellHash> view_grid;
  static constexpr double kCellSizeM = 25.0;
};

Eigen::Vector3d ComputeObsNormalWorld(const DiffuseContext& ctx, const LoadedDiffuseView& v,
                                      int ui, int vi) {
  if (ui <= 0 || ui + 1 >= v.width || vi <= 0 || vi + 1 >= v.height)
    return Eigen::Vector3d::Zero();
  const auto& rays = ctx.cam_rays[v.camera_id];
  const auto& valid = ctx.cam_ray_valid[v.camera_id];
  const size_t n_px = size_t(v.width) * size_t(v.height);
  if (rays.size() != n_px || valid.size() != n_px)
    return Eigen::Vector3d::Zero();
  const size_t idx = size_t(vi) * size_t(v.width) + size_t(ui);
  const size_t il = idx - 1, ir = idx + 1;
  const size_t iu = idx - size_t(v.width), id = idx + size_t(v.width);
  if (!valid[idx] || !valid[il] || !valid[ir] || !valid[iu] || !valid[id])
    return Eigen::Vector3d::Zero();
  const float d0 = DepthMeters(v.depth_mm[idx]);
  const float dl = DepthMeters(v.depth_mm[il]), dr = DepthMeters(v.depth_mm[ir]),
              du = DepthMeters(v.depth_mm[iu]), dd = DepthMeters(v.depth_mm[id]);
  if (d0 <= 0.25f || dl <= 0.25f || dr <= 0.25f || du <= 0.25f || dd <= 0.25f)
    return Eigen::Vector3d::Zero();
  const float jump_tol = 0.08f * d0 + 0.04f;
  if (std::max({std::abs(dl - d0), std::abs(dr - d0), std::abs(du - d0), std::abs(dd - d0)}) >
      jump_tol)
    return Eigen::Vector3d::Zero();
  const Eigen::Vector3d pc = rays[idx] * double(d0);
  const Eigen::Vector3d pl = rays[il] * double(dl);
  const Eigen::Vector3d pr = rays[ir] * double(dr);
  const Eigen::Vector3d pu = rays[iu] * double(du);
  const Eigen::Vector3d pd = rays[id] * double(dd);
  Eigen::Vector3d n_cam = (pr - pl).cross(pd - pu);
  const double n_len = n_cam.norm();
  if (n_len <= 1e-8)
    return Eigen::Vector3d::Zero();
  n_cam /= n_len;
  if (n_cam.dot(-pc) < 0.0)
    n_cam = -n_cam;
  if (n_cam.dot(-pc.normalized()) < 0.20)
    return Eigen::Vector3d::Zero();
  return (v.rot.transpose() * n_cam).normalized();
}

DiffuseContext BuildDiffuseContext(const Reconstruction& model, const fs::path& diffuse_views_path) {
  DiffuseContext ctx;
  {
    BinaryReader in(diffuse_views_path);
    char magic[4]{};
    in.Bytes(magic, 4);
    if (std::memcmp(magic, kDiffuseMagic, 4) != 0)
      throw std::runtime_error("Invalid diffuse_views.bin magic");
    const uint32_t version = in.Value<uint32_t>();
    if (version != kDiffuseVersion)
      throw std::runtime_error("Unsupported diffuse_views.bin version");
    const uint32_t num_views = in.Value<uint32_t>();
    for (int c = 0; c < 2; ++c) {
      ctx.grids[c].width = in.Value<int32_t>();
      ctx.grids[c].height = in.Value<int32_t>();
      ctx.grids[c].scale_x = in.Value<double>();
      ctx.grids[c].scale_y = in.Value<double>();
    }
    ctx.views.resize(num_views);
    for (uint32_t k = 0; k < num_views; ++k) {
      auto& v = ctx.views[k];
      v.image_id = in.Value<uint32_t>();
      v.camera_id = in.Value<uint32_t>();
      v.width = in.Value<int32_t>();
      v.height = in.Value<int32_t>();
      if (v.image_id >= model.images.size() || !model.images[v.image_id].registered ||
          v.camera_id >= 2 || v.width != ctx.grids[v.camera_id].width ||
          v.height != ctx.grids[v.camera_id].height) {
        throw std::runtime_error("Invalid view entry in diffuse_views.bin");
      }
      const size_t n_px = size_t(v.width) * size_t(v.height);
      v.depth_mm.resize(n_px);
      v.weight.resize(n_px);
      v.srgb.resize(n_px * 3);
      in.Bytes(v.depth_mm.data(), n_px * sizeof(uint16_t));
      in.Bytes(v.weight.data(), n_px);
      in.Bytes(v.srgb.data(), n_px * 3);
      const auto& pose = model.images[v.image_id].pose;
      v.rot = pose.Rotation().toRotationMatrix();
      v.trans = pose.Translation();
      v.center = pose.Center();
      v.fwd = v.rot.row(2).transpose();
    }
    in.End();
  }
  for (uint32_t k = 0; k < ctx.views.size(); ++k) {
    const auto& c = ctx.views[k].center;
    const ViewCellKey key{int64_t(std::floor(c.x() / DiffuseContext::kCellSizeM)),
                          int64_t(std::floor(c.y() / DiffuseContext::kCellSizeM)),
                          int64_t(std::floor(c.z() / DiffuseContext::kCellSizeM))};
    ctx.view_grid[key].push_back(k);
  }

  // Precompute camera-grid unit rays once per lens (~2 MB total); world normals are
  // evaluated on demand only for vertices with opposing-hemisphere observations.
  for (int c = 0; c < 2; ++c) {
    const auto& grid = ctx.grids[c];
    if (grid.width <= 0 || grid.height <= 0 || grid.scale_x <= 0.0 || grid.scale_y <= 0.0)
      continue;
    const size_t n_px = size_t(grid.width) * size_t(grid.height);
    ctx.cam_rays[c].assign(n_px, Eigen::Vector3d::Zero());
    ctx.cam_ray_valid[c].assign(n_px, 0);
    const Camera& cam = model.cameras[c];
    if (cam.params[0] <= 0.0 || cam.params[1] <= 0.0)
      continue;
    double max_r = 0.0;
    try {
      max_r = cam.Radius(FieldOfViewDegrees);
    } catch (...) {
      continue;
    }
    const double max_r2 = max_r * max_r;
    for (int y = 0; y < grid.height; ++y) {
      const double py = (double(y) + 0.5) / grid.scale_y;
      const double ny = (py - cam.params[3]) / cam.params[1];
      for (int x = 0; x < grid.width; ++x) {
        const double px = (double(x) + 0.5) / grid.scale_x;
        const double nx = (px - cam.params[2]) / cam.params[0];
        if (nx * nx + ny * ny > max_r2)
          continue;
        try {
          const Eigen::Vector3d r = cam.Ray({px, py});
          if (r.allFinite() && r.z() > 0.05) {
            const size_t idx = size_t(y) * size_t(grid.width) + size_t(x);
            ctx.cam_rays[c][idx] = r;
            ctx.cam_ray_valid[c][idx] = 1;
          }
        } catch (...) {
        }
      }
    }
  }
  return ctx;
}

void RecolorVertexRange(const DiffuseContext& ctx, const Reconstruction& model,
                        const ShutterMotion* motion, uint8_t* verts, size_t count, int workers,
                        uint64_t& recolored_points, uint64_t& fallback_points,
                        uint64_t& recolored_two_view, std::vector<uint32_t>& view_hist) {
  constexpr double kTier1MaxDistM = 25.0;
  constexpr double kTier1MaxDistSq = kTier1MaxDistM * kTier1MaxDistM;
  constexpr double kTier2MaxDistM = 50.0;
  constexpr double kTier2MaxDistSq = kTier2MaxDistM * kTier2MaxDistM;
  constexpr double kPreFilterFwdCos = 0.18;  // ~79.6 deg, aligns with 79 deg FOV gate
  constexpr double kSweepMinSepCos = 0.985;  // ~10 deg angular sweep spacing
  constexpr size_t kNearestQuota = 8;
  constexpr size_t kMaxVisibleObs = 24;
  constexpr size_t kGapFillTargetObs = 12;
  constexpr size_t kTier2TriggerObs = 6;
  constexpr size_t kMaxTestedViews = 256;
  constexpr double kTwoViewMaxLumEv = 0.35;
  constexpr double kTwoViewMaxSrgbL1 = 0.10;

  struct CandView {
    double dist_sq = 0.0;
    uint32_t k = 0;
  };
  struct ColorObs {
    float lum = 0.0f;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    float w = 0.0f;
    uint32_t k = 0;
    int ui = 0, vi = 0;
    Eigen::Vector3d dir = Eigen::Vector3d::Zero();
    double signed_err = 0.0;
  };
  struct WorkerScratch {
    std::vector<CandView> cands;
    std::vector<CandView> tier2_cands;
    std::vector<Eigen::Vector3d> sweep_dirs;
    std::vector<uint8_t> tested_flag;
    std::vector<ColorObs> obs;
    std::vector<ColorObs> side_a;
    std::vector<ColorObs> side_b;
    std::vector<Eigen::Vector3d> winning_normals;
  };

  const auto& srgb_lut = SrgbLut();
  std::vector<uint8_t> recolored(count, 0);
  std::vector<uint8_t> used_two_view(count, 0);
  std::vector<uint16_t> valid_views(count, 0);

  ParallelFor(count, workers, 256, [&](size_t idx) {
    thread_local WorkerScratch scratch;
    float xyz[3]{};
    std::memcpy(xyz, verts + idx * 27, 12);
    const Eigen::Vector3d X(xyz[0], xyz[1], xyz[2]);

    const int64_t gx = int64_t(std::floor(X.x() / DiffuseContext::kCellSizeM));
    const int64_t gy = int64_t(std::floor(X.y() / DiffuseContext::kCellSizeM));
    const int64_t gz = int64_t(std::floor(X.z() / DiffuseContext::kCellSizeM));

    auto& cands = scratch.cands;
    cands.clear();
    for (int64_t dz = -1; dz <= 1; ++dz) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dx = -1; dx <= 1; ++dx) {
          const auto it = ctx.view_grid.find({gx + dx, gy + dy, gz + dz});
          if (it == ctx.view_grid.end())
            continue;
          for (const uint32_t k : it->second) {
            const Eigen::Vector3d diff = ctx.views[k].center - X;
            const double d2 = diff.squaredNorm();
            if (d2 > kTier1MaxDistSq || d2 < 0.0625)
              continue;
            if ((-diff).dot(ctx.views[k].fwd) <= kPreFilterFwdCos * std::sqrt(d2))
              continue;
            cands.push_back({d2, k});
          }
        }
      }
    }
    std::sort(cands.begin(), cands.end(), [](const CandView& a, const CandView& b) {
      return a.dist_sq != b.dist_sq ? a.dist_sq < b.dist_sq : a.k < b.k;
    });

    auto& obs = scratch.obs;
    auto& sweep_dirs = scratch.sweep_dirs;
    auto& tested_flag = scratch.tested_flag;
    obs.clear();
    sweep_dirs.clear();
    size_t tested_count = 0;

    auto test_view = [&](uint32_t k) {
      ++tested_count;
      const auto& v = ctx.views[k];
      const auto& grid = ctx.grids[v.camera_id];
      double u = 0.0, v_coord = 0.0, d_proj = 0.0, cos_theta = 0.0;
      if (!ProjectPointToDiffuseView(model, motion, grid, v, X, u, v_coord, d_proj, cos_theta))
        return;

      const int x0 = int(std::floor(u));
      const int y0 = int(std::floor(v_coord));
      if (x0 < 0 || y0 < 0 || x0 + 1 >= v.width || y0 + 1 >= v.height)
        return;
      const size_t w00_idx = size_t(y0) * size_t(v.width) + size_t(x0);
      const size_t w10_idx = w00_idx + 1;
      const size_t w01_idx = w00_idx + size_t(v.width);
      const size_t w11_idx = w01_idx + 1;
      // Strict 4-corner static-mask guard prevents sky/person/rig bleed.
      if (v.weight[w00_idx] < 64 || v.weight[w10_idx] < 64 || v.weight[w01_idx] < 64 ||
          v.weight[w11_idx] < 64)
        return;

      const int ui = int(std::lround(u));
      const int vi = int(std::lround(v_coord));
      const size_t nidx = size_t(vi) * size_t(v.width) + size_t(ui);
      const uint8_t w_u8 = v.weight[nidx];
      if (w_u8 < 64)
        return;

      const float fx = float(u - x0), fy = float(v_coord - y0);
      const float w00 = (1.0f - fx) * (1.0f - fy);
      const float w10 = fx * (1.0f - fy);
      const float w01 = (1.0f - fx) * fy;
      const float w11 = fx * fy;

      const float d00 = DepthMeters(v.depth_mm[w00_idx]);
      const float d10 = DepthMeters(v.depth_mm[w10_idx]);
      const float d01 = DepthMeters(v.depth_mm[w01_idx]);
      const float d11 = DepthMeters(v.depth_mm[w11_idx]);

      float d_j = 0.0f;
      float step_d = 0.0f;
      const float c_min = std::min({d00, d10, d01, d11});
      const float c_max = std::max({d00, d10, d01, d11});
      if (c_min > 0.25f && (c_max - c_min) <= std::max(0.15f, 0.08f * c_min)) {
        // Continuous local surface: bilinear depth eliminates nearest-pixel oblique bias.
        d_j = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
      } else {
        d_j = DepthMeters(v.depth_mm[nidx]);
        if (d_j <= 0.25f)
          return;
        if (ui > 0 && ui + 1 < v.width && vi > 0 && vi + 1 < v.height) {
          const float dl = DepthMeters(v.depth_mm[nidx - 1]);
          const float dr = DepthMeters(v.depth_mm[nidx + 1]);
          const float du = DepthMeters(v.depth_mm[nidx - size_t(v.width)]);
          const float dd = DepthMeters(v.depth_mm[nidx + size_t(v.width)]);
          if (dl > 0.25f && dr > 0.25f && du > 0.25f && dd > 0.25f) {
            const float local_step = std::max(0.5f * std::abs(dr - dl), 0.5f * std::abs(dd - du));
            if (local_step <= 0.12f * d_j + 0.05f)
              step_d = std::min(local_step, 0.08f);
          }
        }
      }

      const double signed_err = d_proj - double(d_j);
      const double occ_tol = std::max(0.05, 0.03 * d_proj) + 0.5 * double(step_d);
      const double fg_tol = std::max(0.10, 0.05 * d_proj) + 0.5 * double(step_d);
      if (signed_err > occ_tol || -signed_err > fg_tol)
        return;

      // Depth-consistent bilinear RGB sampling prevents foreground/background color bleed.
      const float rgb_depth_tol = std::max(0.15f, 0.08f * float(d_proj));
      const size_t c_idx[4] = {w00_idx, w10_idx, w01_idx, w11_idx};
      const float c_d[4] = {d00, d10, d01, d11};
      const float c_w[4] = {w00, w10, w01, w11};
      float r_lin = 0.0f, g_lin = 0.0f, b_lin = 0.0f, w_sum = 0.0f;
      for (int q = 0; q < 4; ++q) {
        if (c_d[q] > 0.25f && std::abs(c_d[q] - float(d_proj)) <= rgb_depth_tol) {
          const size_t p3 = c_idx[q] * 3;
          r_lin += c_w[q] * srgb_lut[v.srgb[p3 + 0]];
          g_lin += c_w[q] * srgb_lut[v.srgb[p3 + 1]];
          b_lin += c_w[q] * srgb_lut[v.srgb[p3 + 2]];
          w_sum += c_w[q];
        }
      }
      if (w_sum > 1e-5f) {
        const float inv = 1.0f / w_sum;
        r_lin *= inv;
        g_lin *= inv;
        b_lin *= inv;
      } else {
        const size_t p3 = nidx * 3;
        r_lin = srgb_lut[v.srgb[p3 + 0]];
        g_lin = srgb_lut[v.srgb[p3 + 1]];
        b_lin = srgb_lut[v.srgb[p3 + 2]];
      }

      const float lum = 0.2126f * r_lin + 0.7152f * g_lin + 0.0722f * b_lin;
      const float w_obs =
          (float(w_u8) / 255.0f) * float(cos_theta) / float(std::max(1.0, d_proj * d_proj));
      if (w_obs > 0.0f) {
        const Eigen::Vector3d dir = (v.center - X).normalized();
        obs.push_back({lum, r_lin, g_lin, b_lin, w_obs, k, ui, vi, dir, signed_err});
      }
    };

    auto scan_tier = [&](const std::vector<CandView>& list, size_t nearest_quota, size_t max_obs,
                         size_t fill_target) {
      if (list.empty())
        return;
      tested_flag.assign(list.size(), 0);
      const size_t n_near = std::min(nearest_quota, list.size());
      for (size_t i = 0; i < n_near && obs.size() < max_obs && tested_count < kMaxTestedViews;
           ++i) {
        tested_flag[i] = 1;
        sweep_dirs.push_back((ctx.views[list[i].k].center - X).normalized());
        test_view(list[i].k);
      }
      // Phase 2: angularly diverse sweep across all remaining candidates so views behind a wall
      // never starve unoccluded viewpoints on the visible side.
      for (size_t i = n_near;
           i < list.size() && obs.size() < max_obs && tested_count < kMaxTestedViews; ++i) {
        const Eigen::Vector3d dir = (ctx.views[list[i].k].center - X).normalized();
        bool diverse = true;
        for (const auto& sd : sweep_dirs) {
          if (dir.dot(sd) >= kSweepMinSepCos) {
            diverse = false;
            break;
          }
        }
        if (diverse) {
          tested_flag[i] = 1;
          sweep_dirs.push_back(dir);
          test_view(list[i].k);
        }
      }
      // Phase 3: dense gap fill in distance order if narrow visibility corridors remain underfilled.
      if (obs.size() < fill_target) {
        for (size_t i = n_near;
             i < list.size() && obs.size() < fill_target && tested_count < kMaxTestedViews; ++i) {
          if (!tested_flag[i]) {
            tested_flag[i] = 1;
            test_view(list[i].k);
          }
        }
      }
    };

    scan_tier(cands, kNearestQuota, kMaxVisibleObs, kGapFillTargetObs);

    // Phase 4: Tier-2 (25..50 m) outer shell, queried only when Tier-1 yields < kTier2TriggerObs.
    if (obs.size() < kTier2TriggerObs && tested_count < kMaxTestedViews) {
      auto& tier2 = scratch.tier2_cands;
      tier2.clear();
      for (int64_t dz = -2; dz <= 2; ++dz) {
        for (int64_t dy = -2; dy <= 2; ++dy) {
          for (int64_t dx = -2; dx <= 2; ++dx) {
            const auto it = ctx.view_grid.find({gx + dx, gy + dy, gz + dz});
            if (it == ctx.view_grid.end())
              continue;
            for (const uint32_t k : it->second) {
              const Eigen::Vector3d diff = ctx.views[k].center - X;
              const double d2 = diff.squaredNorm();
              if (d2 <= kTier1MaxDistSq || d2 > kTier2MaxDistSq)
                continue;
              if ((-diff).dot(ctx.views[k].fwd) <= kPreFilterFwdCos * std::sqrt(d2))
                continue;
              tier2.push_back({d2, k});
            }
          }
        }
      }
      if (!tier2.empty()) {
        std::sort(tier2.begin(), tier2.end(), [](const CandView& a, const CandView& b) {
          return a.dist_sq != b.dist_sq ? a.dist_sq < b.dist_sq : a.k < b.k;
        });
        scan_tier(tier2, 0, kGapFillTargetObs, kGapFillTargetObs);
      }
    }

    if (obs.size() < 2)
      return;

    bool has_opposing = false;
    for (size_t a = 0; a < obs.size() && !has_opposing; ++a) {
      for (size_t b = a + 1; b < obs.size(); ++b) {
        if (obs[a].dir.dot(obs[b].dir) < -0.25) {
          has_opposing = true;
          break;
        }
      }
    }

    bool split_applied = false;
    if (has_opposing) {
      auto obs_score = [](const ColorObs& o) {
        return double(o.w) * std::exp(-std::max(0.0, o.signed_err) / 0.02 -
                                      std::max(0.0, -o.signed_err) / 0.08);
      };
      size_t best_anchor = 0;
      double best_anchor_score = -1.0;
      for (size_t i = 0; i < obs.size(); ++i) {
        const double s = obs_score(obs[i]);
        if (s > best_anchor_score) {
          best_anchor_score = s;
          best_anchor = i;
        }
      }
      const Eigen::Vector3d dir_anchor = obs[best_anchor].dir;
      auto& side_a = scratch.side_a;
      auto& side_b = scratch.side_b;
      side_a.clear();
      side_b.clear();
      double score_a = 0.0, score_b = 0.0;
      for (const auto& o : obs) {
        const double dp = o.dir.dot(dir_anchor);
        const double sc = obs_score(o);
        if (dp >= 0.15) {
          side_a.push_back(o);
          score_a += sc;
        } else if (dp <= -0.15) {
          side_b.push_back(o);
          score_b += sc;
        }
      }
      auto& winning = (score_a >= score_b) ? side_a : side_b;
      auto& winning_normals = scratch.winning_normals;
      winning_normals.resize(winning.size());
      Eigen::Vector3d n_sum = Eigen::Vector3d::Zero();
      for (size_t i = 0; i < winning.size(); ++i) {
        const auto& o = winning[i];
        const Eigen::Vector3d nw = ComputeObsNormalWorld(ctx, ctx.views[o.k], o.ui, o.vi);
        winning_normals[i] = nw;
        if (nw.squaredNorm() > 0.25)
          n_sum += double(o.w) * nw;
      }
      if (n_sum.squaredNorm() > 1e-8) {
        const Eigen::Vector3d n_dom = n_sum.normalized();
        size_t keep = 0;
        for (size_t i = 0; i < winning.size(); ++i) {
          if (winning_normals[i].squaredNorm() > 0.25 && winning_normals[i].dot(n_dom) < 0.25)
            continue;
          if (keep != i)
            winning[keep] = winning[i];
          ++keep;
        }
        winning.resize(keep);
      }
      obs.swap(winning);
      split_applied = true;
    }

    if (obs.size() < 2)
      return;

    if (!split_applied && obs.size() == 2) {
      const double l0 = std::max(double(obs[0].lum), 1e-4);
      const double l1 = std::max(double(obs[1].lum), 1e-4);
      if (std::abs(std::log2(l0 / l1)) > kTwoViewMaxLumEv)
        return;
      const double dr = std::abs(double(LinToSrgbU8(obs[0].r)) - double(LinToSrgbU8(obs[1].r)));
      const double dg = std::abs(double(LinToSrgbU8(obs[0].g)) - double(LinToSrgbU8(obs[1].g)));
      const double db = std::abs(double(LinToSrgbU8(obs[0].b)) - double(LinToSrgbU8(obs[1].b)));
      if ((dr + dg + db) / (3.0 * 255.0) > kTwoViewMaxSrgbL1)
        return;
      const double tw = double(obs[0].w) + double(obs[1].w);
      if (tw <= 0.0)
        return;
      const double sr = (double(obs[0].w) * double(obs[0].r) + double(obs[1].w) * double(obs[1].r)) / tw;
      const double sg = (double(obs[0].w) * double(obs[0].g) + double(obs[1].w) * double(obs[1].g)) / tw;
      const double sb = (double(obs[0].w) * double(obs[0].b) + double(obs[1].w) * double(obs[1].b)) / tw;
      verts[idx * 27 + 24] = LinToSrgbU8(float(sr));
      verts[idx * 27 + 25] = LinToSrgbU8(float(sg));
      verts[idx * 27 + 26] = LinToSrgbU8(float(sb));
      recolored[idx] = 1;
      used_two_view[idx] = 1;
      valid_views[idx] = 2;
      return;
    }

    std::sort(obs.begin(), obs.end(), [](const ColorObs& a, const ColorObs& b) {
      if (a.lum != b.lum)
        return a.lum < b.lum;
      return a.k < b.k;
    });
    double total_w = 0.0;
    for (const auto& o : obs)
      total_w += double(o.w);
    if (total_w <= 0.0)
      return;

    const double lo_w = 0.25 * total_w;
    const double hi_w = 0.65 * total_w;
    double cum = 0.0;
    double sum_w = 0.0, sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
    for (const auto& o : obs) {
      const double next = cum + double(o.w);
      const double overlap = std::min(next, hi_w) - std::max(cum, lo_w);
      if (overlap > 0.0) {
        sum_w += overlap;
        sum_r += overlap * double(o.r);
        sum_g += overlap * double(o.g);
        sum_b += overlap * double(o.b);
      }
      cum = next;
    }
    if (sum_w <= 0.0)
      return;

    verts[idx * 27 + 24] = LinToSrgbU8(float(sum_r / sum_w));
    verts[idx * 27 + 25] = LinToSrgbU8(float(sum_g / sum_w));
    verts[idx * 27 + 26] = LinToSrgbU8(float(sum_b / sum_w));
    recolored[idx] = 1;
    valid_views[idx] = uint16_t(std::min<size_t>(obs.size(), 64));
  });

  for (size_t idx = 0; idx < count; ++idx) {
    if (recolored[idx]) {
      ++recolored_points;
      if (used_two_view[idx])
        ++recolored_two_view;
      ++view_hist[valid_views[idx]];
    } else {
      ++fallback_points;
    }
  }
}

Json BuildRecolorSummary(uint64_t vertex_count, uint64_t recolored_points, uint64_t fallback_points,
                         uint64_t recolored_two_view, const std::vector<uint32_t>& view_hist) {
  uint32_t median_valid_views = 0;
  if (recolored_points > 0) {
    const uint64_t target = (recolored_points + 1) / 2;
    uint64_t cum = 0;
    for (uint32_t k = 0; k < view_hist.size(); ++k) {
      cum += view_hist[k];
      if (cum >= target) {
        median_valid_views = k;
        break;
      }
    }
  }

  const double ratio = vertex_count > 0 ? double(recolored_points) / double(vertex_count) : 0.0;
  Log("Diffuse PLY recolor: recolored " + std::to_string(recolored_points) + "/" +
      std::to_string(vertex_count) + " vertices (" + std::to_string(100.0 * ratio) +
      "%, two_view=" + std::to_string(recolored_two_view) +
      ", median_valid_views=" + std::to_string(median_valid_views) + ")");
  return {{"enabled", true},
          {"total_points", vertex_count},
          {"recolored_points", recolored_points},
          {"recolored_two_view", recolored_two_view},
          {"fallback_points", fallback_points},
          {"recolored_ratio", ratio},
          {"median_valid_views", median_valid_views}};
}
}  // namespace

void WriteDiffuseViewsArchive(const fs::path& path, const std::array<PhotometricCamGrid, 2>& grids,
                              const std::vector<DiffuseViewRecord>& views) {
  BinaryWriter out(path);
  out.Bytes(kDiffuseMagic, 4);
  out.Value(kDiffuseVersion);
  out.Value(uint32_t(views.size()));
  for (int c = 0; c < 2; ++c) {
    out.Value(int32_t(grids[c].width));
    out.Value(int32_t(grids[c].height));
    out.Value(double(grids[c].scale_x));
    out.Value(double(grids[c].scale_y));
  }
  for (const auto& v : views) {
    if (v.camera_id >= 2)
      throw std::runtime_error("Invalid camera id in diffuse views archive");
    const auto& grid = grids[v.camera_id];
    if (v.depth_mm.width != grid.width || v.depth_mm.height != grid.height ||
        v.depth_mm.type != PixelType::U16 || v.depth_mm.channels != 1 ||
        v.diffuse_weight.width != grid.width || v.diffuse_weight.height != grid.height ||
        v.diffuse_weight.type != PixelType::U8 || v.diffuse_weight.channels != 1 ||
        v.srgb_cal.width != grid.width || v.srgb_cal.height != grid.height ||
        v.srgb_cal.type != PixelType::U8 || v.srgb_cal.channels != 3) {
      throw std::runtime_error("Diffuse view matrix shape mismatch");
    }
    out.Value(v.image_id);
    out.Value(v.camera_id);
    out.Value(int32_t(grid.width));
    out.Value(int32_t(grid.height));
    for (int y = 0; y < grid.height; ++y)
      out.Bytes(v.depth_mm.Row<uint16_t>(y), size_t(grid.width) * sizeof(uint16_t));
    for (int y = 0; y < grid.height; ++y)
      out.Bytes(v.diffuse_weight.Row<uint8_t>(y), size_t(grid.width));
    for (int y = 0; y < grid.height; ++y)
      out.Bytes(v.srgb_cal.Row<uint8_t>(y), size_t(grid.width) * 3);
  }
  out.Commit();
}

Json RecolorPlyDiffuseBuffer(std::vector<uint8_t>& vertices_buf, uint64_t vertex_count,
                             const fs::path& ply_path, const Reconstruction& model,
                             const ShutterMotion* motion, const fs::path& diffuse_views_path,
                             int workers) {
  if (vertices_buf.size() != size_t(vertex_count) * 27ULL)
    throw std::runtime_error("Unexpected PLY buffer size in RecolorPlyDiffuseBuffer");
  const DiffuseContext ctx = BuildDiffuseContext(model, diffuse_views_path);
  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  uint64_t recolored_two_view = 0;
  std::vector<uint32_t> view_hist(65, 0);
  if (vertex_count > 0)
    RecolorVertexRange(ctx, model, motion, vertices_buf.data(), size_t(vertex_count), workers,
                       recolored_points, fallback_points, recolored_two_view, view_hist);

  fs::create_directories(ply_path.parent_path());
  auto pending = ply_path;
  pending += ".recolor.pending";
  {
    const std::string header =
        "ply\nformat binary_little_endian 1.0\nelement vertex " + std::to_string(vertex_count) +
        "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty "
        "float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar "
        "blue\nend_header\n";
    std::vector<char> io_buf(4ULL << 20);
    std::ofstream out;
    out.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
    out.open(pending, std::ios::binary);
    if (!out)
      throw std::runtime_error("Cannot create recolored PLY: " + pending.u8string());
    out.write(header.data(), std::streamsize(header.size()));
    if (!vertices_buf.empty())
      out.write(reinterpret_cast<const char*>(vertices_buf.data()),
                std::streamsize(vertices_buf.size()));
    out.close();
    if (!out)
      throw std::runtime_error("Incomplete recolored PLY write");
  }
  VerifyInitializationPly(pending, vertex_count);
  PublishFile(pending, ply_path);
  return BuildRecolorSummary(vertex_count, recolored_points, fallback_points, recolored_two_view,
                             view_hist);
}

Json RecolorPlyDiffuse(const fs::path& ply_path, const Reconstruction& model,
                       const ShutterMotion* motion, const fs::path& diffuse_views_path,
                       int workers) {
  const DiffuseContext ctx = BuildDiffuseContext(model, diffuse_views_path);

  std::fstream ply(ply_path, std::ios::in | std::ios::out | std::ios::binary);
  if (!ply.is_open())
    throw std::runtime_error("Cannot open PLY for diffuse recoloring: " + ply_path.u8string());

  std::string line;
  uint64_t vertex_count = 0;
  bool seen_format = false;
  bool seen_end = false;
  int prop_count = 0;
  while (std::getline(ply, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line == "format binary_little_endian 1.0") {
      seen_format = true;
    } else if (line.rfind("element vertex ", 0) == 0) {
      vertex_count = std::stoull(line.substr(15));
    } else if (line.rfind("property ", 0) == 0) {
      ++prop_count;
    } else if (line == "end_header") {
      seen_end = true;
      break;
    }
  }
  if (!seen_format || !seen_end || prop_count != 9)
    throw std::runtime_error("Unexpected PLY header layout in RecolorPlyDiffuse");

  const std::streampos data_offset = ply.tellg();
  ply.seekg(0, std::ios::end);
  const std::streamoff total_bytes = ply.tellg() - data_offset;
  if (uint64_t(total_bytes) != vertex_count * 27ULL)
    throw std::runtime_error("Unexpected PLY binary payload size in RecolorPlyDiffuse");

  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  uint64_t recolored_two_view = 0;
  std::vector<uint32_t> view_hist(65, 0);

  constexpr uint64_t kChunkVertices = 262144;
  std::vector<uint8_t> chunk_buf;
  for (uint64_t offset = 0; offset < vertex_count; offset += kChunkVertices) {
    const uint64_t count = std::min(kChunkVertices, vertex_count - offset);
    chunk_buf.resize(size_t(count) * 27);

    ply.seekg(data_offset + std::streamoff(offset * 27ULL));
    ply.read(reinterpret_cast<char*>(chunk_buf.data()), std::streamsize(chunk_buf.size()));
    if (!ply)
      throw std::runtime_error("Failed to read PLY chunk in RecolorPlyDiffuse");

    RecolorVertexRange(ctx, model, motion, chunk_buf.data(), size_t(count), workers,
                       recolored_points, fallback_points, recolored_two_view, view_hist);

    ply.seekp(data_offset + std::streamoff(offset * 27ULL));
    ply.write(reinterpret_cast<const char*>(chunk_buf.data()), std::streamsize(chunk_buf.size()));
    if (!ply)
      throw std::runtime_error("Failed to write recolored PLY chunk");
  }

  ply.flush();
  ply.close();
  VerifyInitializationPly(ply_path, vertex_count);
  return BuildRecolorSummary(vertex_count, recolored_points, fallback_points, recolored_two_view,
                             view_hist);
}

Json RecolorInitShardsDiffuse(const fs::path& shards_dir, const Reconstruction& model,
                              const ShutterMotion* motion, const fs::path& diffuse_views_path,
                              int workers) {
  InitShardIndex idx = VerifyInitShards(shards_dir);
  const DiffuseContext ctx = BuildDiffuseContext(model, diffuse_views_path);

  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  uint64_t recolored_two_view = 0;
  std::vector<uint32_t> view_hist(65, 0);

  constexpr uint64_t kChunkVertices = 262144;
  std::vector<uint8_t> raw15;
  std::vector<uint8_t> buf27;
  struct PendingCleanup {
    fs::path path;
    bool active = true;
    ~PendingCleanup() {
      if (active) {
        std::error_code ec;
        fs::remove(path, ec);
      }
    }
  };
  for (const auto& t : idx.tiles) {
    const fs::path tile_path = shards_dir / InitShardTileFilename(t.gx, t.gy);
    fs::path pending = tile_path;
    pending += ".recolor.pending";
    PendingCleanup pending_cleanup{pending, true};
    {
      std::ifstream in(tile_path, std::ios::binary);
      std::ofstream out(pending, std::ios::binary | std::ios::trunc);
      if (!in || !out)
        throw std::runtime_error("Cannot open init shard for diffuse recoloring: " +
                                 tile_path.u8string());
      uint64_t remaining = t.point_count;
      while (remaining > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunkVertices, remaining));
        raw15.resize(n * kInitShardRecordBytes);
        buf27.assign(n * 27ULL, 0u);
        if (!in.read(reinterpret_cast<char*>(raw15.data()),
                     static_cast<std::streamsize>(raw15.size())))
          throw std::runtime_error("Failed reading init shard chunk in RecolorInitShardsDiffuse");
        for (size_t i = 0; i < n; ++i) {
          std::memcpy(buf27.data() + i * 27ULL, raw15.data() + i * kInitShardRecordBytes, 12u);
          std::memcpy(buf27.data() + i * 27ULL + 24u,
                      raw15.data() + i * kInitShardRecordBytes + 12u, 3u);
        }
        RecolorVertexRange(ctx, model, motion, buf27.data(), n, workers, recolored_points,
                           fallback_points, recolored_two_view, view_hist);
        for (size_t i = 0; i < n; ++i) {
          std::memcpy(raw15.data() + i * kInitShardRecordBytes + 12u,
                      buf27.data() + i * 27ULL + 24u, 3u);
        }
        out.write(reinterpret_cast<const char*>(raw15.data()),
                  static_cast<std::streamsize>(raw15.size()));
        if (!out)
          throw std::runtime_error("Failed writing recolored init shard chunk");
        remaining -= n;
      }
      in.close();
      out.close();
      if (!out)
        throw std::runtime_error("Incomplete recolored init shard write");
    }
    PublishFile(pending, tile_path);
    pending_cleanup.active = false;
  }
  idx.flags |= InitShardIndex::kFlagDiffuseRecolored;
  WriteInitShardIndex(shards_dir / "index.bin", idx);
  return BuildRecolorSummary(idx.total_points, recolored_points, fallback_points,
                             recolored_two_view, view_hist);
}
}  // namespace geosun
