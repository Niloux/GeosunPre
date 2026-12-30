#include "geometry/photometric_internal.h"
#include "gpu/diffuse_recolor_cuda.h"
#include "io/cache.h"
#include "io/init_shards.h"
#include "io/las.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace geosun {
namespace {
using photometric_internal::ViewCellHash;
using photometric_internal::ViewCellKey;

constexpr char kDiffuseMagic[4] = {'G', 'S', 'D', 'V'};
constexpr uint32_t kDiffuseVersion = kDiffuseViewsFormatVersion;

struct LoadedDiffuseGrid {
  int32_t width = 0, height = 0;
  double scale_x = 1.0, scale_y = 1.0;
};

struct LoadedDiffuseView {
  uint32_t image_id = 0, camera_id = 0;
  int32_t width = 0, height = 0;
  size_t pixel_offset = 0;
  size_t pixel_count = 0;
  Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
  Eigen::Vector3d trans = Eigen::Vector3d::Zero();
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Vector3d fwd = Eigen::Vector3d::UnitZ();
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
  std::unique_ptr<uint16_t[]> all_depth_mm;
  std::unique_ptr<uint8_t[]> all_weight;
  std::unique_ptr<uint8_t[]> all_srgb;
  size_t total_pixels = 0;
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
  const uint16_t* depth_mm = ctx.all_depth_mm.get() + v.pixel_offset;
  const float d0 = DepthMeters(depth_mm[idx]);
  const float dl = DepthMeters(depth_mm[il]), dr = DepthMeters(depth_mm[ir]),
              du = DepthMeters(depth_mm[iu]), dd = DepthMeters(depth_mm[id]);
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
    const uint64_t file_size = fs::file_size(diffuse_views_path);
    constexpr uint64_t kHeaderBytes = 4u + 4u + 4u + 2u * (4u + 4u + 8u + 8u);  // 60 bytes
    if (file_size < kHeaderBytes)
      throw std::runtime_error("Truncated diffuse_views.bin header");

    std::vector<char> io_buf(8ULL << 20);
    std::ifstream in;
    in.open(diffuse_views_path, std::ios::binary);
    if (!in)
      throw std::runtime_error("Cannot read: " + diffuse_views_path.u8string());
    in.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));

    auto read_bytes = [&](void* dst, size_t n) {
      if (n && !in.read(static_cast<char*>(dst), std::streamsize(n)))
        throw std::runtime_error("Truncated diffuse_views.bin payload");
    };
    auto read_val = [&](auto& v) { read_bytes(&v, sizeof(v)); };

    char magic[4]{};
    read_bytes(magic, 4);
    if (std::memcmp(magic, kDiffuseMagic, 4) != 0)
      throw std::runtime_error("Invalid diffuse_views.bin magic");
    uint32_t version = 0;
    read_val(version);
    if (version != kDiffuseVersion)
      throw std::runtime_error("Unsupported diffuse_views.bin version");
    uint32_t num_views = 0;
    read_val(num_views);
    for (int c = 0; c < 2; ++c) {
      read_val(ctx.grids[c].width);
      read_val(ctx.grids[c].height);
      read_val(ctx.grids[c].scale_x);
      read_val(ctx.grids[c].scale_y);
    }

    const uint64_t fixed_meta_bytes = kHeaderBytes + uint64_t(num_views) * 16ULL;
    if (file_size < fixed_meta_bytes || ((file_size - fixed_meta_bytes) % 6ULL) != 0ULL)
      throw std::runtime_error("Corrupted diffuse_views.bin size");
    ctx.total_pixels = static_cast<size_t>((file_size - fixed_meta_bytes) / 6ULL);
    if (ctx.total_pixels > 0) {
      // Default-initialize (skip zero-fill) since every byte is overwritten sequentially from disk.
      ctx.all_depth_mm.reset(new uint16_t[ctx.total_pixels]);
      ctx.all_weight.reset(new uint8_t[ctx.total_pixels]);
      ctx.all_srgb.reset(new uint8_t[ctx.total_pixels * 3u]);
    }

    ctx.views.resize(num_views);
    size_t pix_cursor = 0;
    for (uint32_t k = 0; k < num_views; ++k) {
      auto& v = ctx.views[k];
      read_val(v.image_id);
      read_val(v.camera_id);
      read_val(v.width);
      read_val(v.height);
      if (v.image_id >= model.images.size() || !model.images[v.image_id].registered ||
          v.camera_id >= 2 || v.width != ctx.grids[v.camera_id].width ||
          v.height != ctx.grids[v.camera_id].height || v.width < 0 || v.height < 0) {
        throw std::runtime_error("Invalid view entry in diffuse_views.bin");
      }
      const size_t n_px = size_t(v.width) * size_t(v.height);
      if (n_px > ctx.total_pixels - pix_cursor)
        throw std::runtime_error("diffuse_views.bin pixel payload exceeds file size");
      v.pixel_offset = pix_cursor;
      v.pixel_count = n_px;
      read_bytes(ctx.all_depth_mm.get() + pix_cursor, n_px * sizeof(uint16_t));
      read_bytes(ctx.all_weight.get() + pix_cursor, n_px);
      read_bytes(ctx.all_srgb.get() + pix_cursor * 3u, n_px * 3u);
      pix_cursor += n_px;
      const auto& pose = model.images[v.image_id].pose;
      v.rot = pose.Rotation().toRotationMatrix();
      v.trans = pose.Translation();
      v.center = pose.Center();
      v.fwd = v.rot.row(2).transpose();
    }
    if (pix_cursor != ctx.total_pixels)
      throw std::runtime_error("Unexpected trailing payload in diffuse_views.bin");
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

inline bool IsValidDiffuseCoord(const float xyz[3]) noexcept {
  constexpr float kMaxCoordM = 1e12f;
  return std::isfinite(xyz[0]) && std::isfinite(xyz[1]) && std::isfinite(xyz[2]) &&
         std::abs(xyz[0]) <= kMaxCoordM && std::abs(xyz[1]) <= kMaxCoordM &&
         std::abs(xyz[2]) <= kMaxCoordM;
}

struct PendingFileCleanup {
  fs::path path;
  bool active = true;
  ~PendingFileCleanup() {
    if (active) {
      std::error_code ec;
      fs::remove(path, ec);
    }
  }
};

// Reference CPU implementation operating directly on strided vertices (27B PLY or 15B init shard),
// used when force_cpu is requested in tests or if a single 2.5 m sub-cell exceeds GPU VRAM capacity.
void RecolorStridedRangeCpu(const DiffuseContext& ctx, const Reconstruction& model,
                            const ShutterMotion* motion, uint8_t* verts, size_t count,
                            size_t stride, size_t rgb_offset, const uint32_t* subset_indices,
                            int workers, uint64_t& recolored_points, uint64_t& fallback_points,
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
    const size_t vert_idx = subset_indices ? size_t(subset_indices[idx]) : idx;
    uint8_t* vptr = verts + vert_idx * stride;
    float xyz[3]{};
    std::memcpy(xyz, vptr, 12);
    if (!IsValidDiffuseCoord(xyz))
      return;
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
      const uint16_t* depth_mm = ctx.all_depth_mm.get() + v.pixel_offset;
      const uint8_t* weight = ctx.all_weight.get() + v.pixel_offset;
      const uint8_t* srgb = ctx.all_srgb.get() + v.pixel_offset * 3u;

      const size_t w00_idx = size_t(y0) * size_t(v.width) + size_t(x0);
      const size_t w10_idx = w00_idx + 1;
      const size_t w01_idx = w00_idx + size_t(v.width);
      const size_t w11_idx = w01_idx + 1;
      if (weight[w00_idx] < 64 || weight[w10_idx] < 64 || weight[w01_idx] < 64 ||
          weight[w11_idx] < 64)
        return;

      const int ui = int(std::lround(u));
      const int vi = int(std::lround(v_coord));
      const size_t nidx = size_t(vi) * size_t(v.width) + size_t(ui);
      const uint8_t w_u8 = weight[nidx];
      if (w_u8 < 64)
        return;

      const float fx = float(u - x0), fy = float(v_coord - y0);
      const float w00 = (1.0f - fx) * (1.0f - fy);
      const float w10 = fx * (1.0f - fy);
      const float w01 = (1.0f - fx) * fy;
      const float w11 = fx * fy;

      const float d00 = DepthMeters(depth_mm[w00_idx]);
      const float d10 = DepthMeters(depth_mm[w10_idx]);
      const float d01 = DepthMeters(depth_mm[w01_idx]);
      const float d11 = DepthMeters(depth_mm[w11_idx]);

      float d_j = 0.0f;
      float step_d = 0.0f;
      const float c_min = std::min({d00, d10, d01, d11});
      const float c_max = std::max({d00, d10, d01, d11});
      if (c_min > 0.25f && (c_max - c_min) <= std::max(0.15f, 0.08f * c_min)) {
        d_j = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
      } else {
        d_j = DepthMeters(depth_mm[nidx]);
        if (d_j <= 0.25f)
          return;
        if (ui > 0 && ui + 1 < v.width && vi > 0 && vi + 1 < v.height) {
          const float dl = DepthMeters(depth_mm[nidx - 1]);
          const float dr = DepthMeters(depth_mm[nidx + 1]);
          const float du = DepthMeters(depth_mm[nidx - size_t(v.width)]);
          const float dd = DepthMeters(depth_mm[nidx + size_t(v.width)]);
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

      const float rgb_depth_tol = std::max(0.15f, 0.08f * float(d_proj));
      const size_t c_idx[4] = {w00_idx, w10_idx, w01_idx, w11_idx};
      const float c_d[4] = {d00, d10, d01, d11};
      const float c_w[4] = {w00, w10, w01, w11};
      float r_lin = 0.0f, g_lin = 0.0f, b_lin = 0.0f, w_sum = 0.0f;
      for (int q = 0; q < 4; ++q) {
        if (c_d[q] > 0.25f && std::abs(c_d[q] - float(d_proj)) <= rgb_depth_tol) {
          const size_t p3 = c_idx[q] * 3;
          r_lin += c_w[q] * srgb_lut[srgb[p3 + 0]];
          g_lin += c_w[q] * srgb_lut[srgb[p3 + 1]];
          b_lin += c_w[q] * srgb_lut[srgb[p3 + 2]];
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
        r_lin = srgb_lut[srgb[p3 + 0]];
        g_lin = srgb_lut[srgb[p3 + 1]];
        b_lin = srgb_lut[srgb[p3 + 2]];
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
      const double sr =
          (double(obs[0].w) * double(obs[0].r) + double(obs[1].w) * double(obs[1].r)) / tw;
      const double sg =
          (double(obs[0].w) * double(obs[0].g) + double(obs[1].w) * double(obs[1].g)) / tw;
      const double sb =
          (double(obs[0].w) * double(obs[0].b) + double(obs[1].w) * double(obs[1].b)) / tw;
      vptr[rgb_offset + 0] = LinToSrgbU8(float(sr));
      vptr[rgb_offset + 1] = LinToSrgbU8(float(sg));
      vptr[rgb_offset + 2] = LinToSrgbU8(float(sb));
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

    vptr[rgb_offset + 0] = LinToSrgbU8(float(sum_r / sum_w));
    vptr[rgb_offset + 1] = LinToSrgbU8(float(sum_g / sum_w));
    vptr[rgb_offset + 2] = LinToSrgbU8(float(sum_b / sum_w));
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

Json BuildRecolorSummary(const char* label, uint64_t vertex_count, uint64_t recolored_points,
                         uint64_t fallback_points, uint64_t recolored_two_view,
                         const std::vector<uint32_t>& view_hist, double elapsed_s,
                         const char* backend, uint64_t cpu_fallback_points = 0) {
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

  (void)label;
  (void)elapsed_s;
  (void)backend;
  (void)cpu_fallback_points;
  const double ratio = vertex_count > 0 ? double(recolored_points) / double(vertex_count) : 0.0;
  Log(std::string(label) + ": recolored " + std::to_string(recolored_points) + "/" +
      std::to_string(vertex_count) + " vertices (" + std::to_string(100.0 * ratio) +
      "%, two_view=" + std::to_string(recolored_two_view) +
      ", median_valid_views=" + std::to_string(median_valid_views) + ", " + backend +
      (cpu_fallback_points > 0
           ? (", cpu_fallback=" + std::to_string(cpu_fallback_points))
           : std::string()) +
      ", " + std::to_string(elapsed_s) + " s)");
  return {{"enabled", true},
          {"total_points", vertex_count},
          {"recolored_points", recolored_points},
          {"recolored_two_view", recolored_two_view},
          {"fallback_points", fallback_points},
          {"recolored_ratio", ratio},
          {"median_valid_views", median_valid_views}};
}

// Overflow-free integer floor division by 10 (exact nesting of 2.5 m sub-cells in 25.0 m cells).
inline int64_t FloorDiv10(int64_t v) noexcept { return v >= 0 ? (v / 10) : ((v + 1) / 10 - 1); }

struct SubCellWork {
  ViewCellKey key{};
  uint32_t pt_begin = 0;
  uint32_t pt_count = 0;
  std::vector<uint32_t> t1_views;
  std::vector<float> t1_dists;
  std::vector<uint32_t> t2_views;
};

}  // namespace

struct DiffuseRecolorer::Impl {
  const Reconstruction& model;
  const ShutterMotion* motion = nullptr;
  int workers = 1;
  bool force_cpu = false;
  DiffuseContext ctx;
  std::vector<diffuse_gpu::GpuViewMeta> gpu_metas;
  std::unique_ptr<diffuse_gpu::GpuDiffuseRecolorer> gpu;

  // Bounded-VRAM LRU cache state (used only when !gpu->AllViewsFit()).
  std::vector<int32_t> view_to_slot;
  std::vector<int32_t> slot_to_view;
  std::vector<uint64_t> slot_last_use;
  uint64_t lru_clock = 0;

  // Scratch buffers reused across batches to avoid repeated large allocations.
  std::vector<Vec3f> sorted_xyz;
  std::vector<uint32_t> sorted_orig_idx;
  std::vector<uint8_t> out_rgb;
  std::vector<uint8_t> out_status;

  Impl(const Reconstruction& m, const ShutterMotion* mot, const fs::path& views_path, int w,
       uint32_t max_gpu_slots_override, bool cpu_only)
      : model(m),
        motion(mot),
        workers(std::max(1, w)),
        force_cpu(cpu_only) {
    [[maybe_unused]] const auto load_started = Clock::now();
    ctx = BuildDiffuseContext(m, views_path);
    if (force_cpu || ctx.views.empty())
      return;

    std::array<diffuse_gpu::GpuCameraGrid, 2> gpu_grids{};
    std::array<std::vector<Vec3f>, 2> gpu_rays;
    for (int c = 0; c < 2; ++c) {
      const Camera& cam = model.cameras[c];
      for (int p = 0; p < 8; ++p)
        gpu_grids[c].params[p] = float(cam.params[p]);
      gpu_grids[c].scale_x = float(ctx.grids[c].scale_x);
      gpu_grids[c].scale_y = float(ctx.grids[c].scale_y);
      gpu_grids[c].width = ctx.grids[c].width;
      gpu_grids[c].height = ctx.grids[c].height;
      gpu_grids[c].has_motion = motion ? 1 : 0;
      gpu_grids[c].rs_axis = motion ? motion->axis : 1;
      gpu_grids[c].rs_axis_size =
          float((motion && motion->axis == 0) ? cam.width : cam.height);

      gpu_rays[c].resize(ctx.cam_rays[c].size());
      for (size_t i = 0; i < ctx.cam_rays[c].size(); ++i) {
        const auto& r = ctx.cam_rays[c][i];
        gpu_rays[c][i] = {float(r.x()), float(r.y()), float(r.z())};
      }
    }

    gpu_metas.resize(ctx.views.size());
    for (size_t k = 0; k < ctx.views.size(); ++k) {
      const auto& v = ctx.views[k];
      auto& gm = gpu_metas[k];
      gm.pixel_offset = static_cast<uint64_t>(v.pixel_offset);
      for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col)
          gm.rot[r * 3 + col] = float(v.rot(r, col));
      gm.center[0] = float(v.center.x());
      gm.center[1] = float(v.center.y());
      gm.center[2] = float(v.center.z());
      gm.fwd[0] = float(v.fwd.x());
      gm.fwd[1] = float(v.fwd.y());
      gm.fwd[2] = float(v.fwd.z());
      if (motion) {
        const Eigen::Vector3d& wv = motion->rotation[v.image_id];
        const Eigen::Vector3d disp = motion->readout[v.camera_id] * motion->velocity[v.image_id];
        gm.rs_rot[0] = float(wv.x());
        gm.rs_rot[1] = float(wv.y());
        gm.rs_rot[2] = float(wv.z());
        gm.rs_disp[0] = float(disp.x());
        gm.rs_disp[1] = float(disp.y());
        gm.rs_disp[2] = float(disp.z());
      }
      gm.orig_k = static_cast<uint32_t>(k);
      gm.width = v.width;
      gm.height = v.height;
      gm.camera_id = v.camera_id;
    }

    gpu = std::make_unique<diffuse_gpu::GpuDiffuseRecolorer>(
        gpu_grids, gpu_rays, ctx.cam_ray_valid, static_cast<uint32_t>(ctx.views.size()),
        max_gpu_slots_override);

    if (gpu->AllViewsFit() && gpu->SlotCapacity() > 0) {
      gpu->UploadAllViewsContiguous(gpu_metas.data(), static_cast<uint32_t>(gpu_metas.size()),
                                    ctx.all_depth_mm.get(), ctx.all_weight.get(),
                                    ctx.all_srgb.get(), ctx.total_pixels);
      // Wait for H2D completion, then immediately reclaim multi-GB host pixel buffers since
      // AllViewsFit() never touches CPU fallback or re-uploads views.
      gpu->Synchronize();
      ctx.all_depth_mm.reset();
      ctx.all_weight.reset();
      ctx.all_srgb.reset();
    } else if (gpu->SlotCapacity() > 0) {
      view_to_slot.assign(ctx.views.size(), -1);
      slot_to_view.assign(gpu->SlotCapacity(), -1);
      slot_last_use.assign(gpu->SlotCapacity(), 0u);
    }
    [[maybe_unused]] const double views_mb = double(ctx.total_pixels * 6u) / (1024.0 * 1024.0);
    Log("Diffuse views ready: " + std::to_string(ctx.views.size()) + " views (" +
        std::to_string(views_mb) + " MB, " + BackendName() +
        ", slots=" + std::to_string(gpu->SlotCapacity()) + ", " +
        std::to_string(Seconds(load_started)) + " s)");
  }

  const char* BackendName() const {
    if (force_cpu || !gpu || gpu->SlotCapacity() == 0)
      return "cpu";
    return gpu->AllViewsFit() ? "cuda" : "cuda-paged";
  }

  // Ensures every view in `active_views` is resident in the GPU LRU pool and returns slot mapping.
  void EnsureViewsResidentLru(const std::vector<uint32_t>& active_views) {
    const uint32_t cap = gpu->SlotCapacity();
    std::vector<uint8_t> pinned(cap, 0u);
    std::vector<uint32_t> missing;
    missing.reserve(active_views.size());
    ++lru_clock;
    for (const uint32_t k : active_views) {
      const int32_t slot = view_to_slot[k];
      if (slot >= 0) {
        pinned[size_t(slot)] = 1u;
        slot_last_use[size_t(slot)] = lru_clock;
      } else {
        missing.push_back(k);
      }
    }
    if (missing.empty())
      return;

    // Collect free or evictable slots sorted by oldest lru_clock first.
    std::vector<uint32_t> victims;
    victims.reserve(cap);
    for (uint32_t s = 0; s < cap; ++s) {
      if (!pinned[s])
        victims.push_back(s);
    }
    if (victims.size() < missing.size())
      throw std::runtime_error("LRU view pool invariant violated: insufficient evictable slots");
    std::nth_element(victims.begin(), victims.begin() + std::ptrdiff_t(missing.size()),
                     victims.end(), [&](uint32_t a, uint32_t b) {
                       return slot_last_use[a] < slot_last_use[b];
                     });

    for (size_t i = 0; i < missing.size(); ++i) {
      const uint32_t k = missing[i];
      const uint32_t slot = victims[i];
      const auto& v = ctx.views[k];
      // Upload first so an exception leaves the LRU mapping table consistent.
      gpu->UploadViewSlot(slot, gpu_metas[k], ctx.all_depth_mm.get() + v.pixel_offset,
                          ctx.all_weight.get() + v.pixel_offset,
                          ctx.all_srgb.get() + v.pixel_offset * 3u, v.pixel_count);
      const int32_t old_view = slot_to_view[slot];
      if (old_view >= 0)
        view_to_slot[size_t(old_view)] = -1;
      slot_to_view[slot] = int32_t(k);
      view_to_slot[k] = int32_t(slot);
      slot_last_use[slot] = lru_clock;
    }
  }

  void DispatchSubCellGroupGpu(const std::vector<SubCellWork>& subcells,
                               const std::vector<uint32_t>& group_subcell_ids,
                               bool is_full_ordered_batch, const uint32_t* view_slot_map,
                               uint8_t* batch_verts, size_t stride, size_t rgb_offset,
                               uint64_t& recolored_points, uint64_t& fallback_points,
                               uint64_t& recolored_two_view, std::vector<uint32_t>& view_hist) {
    constexpr uint32_t kBlockPts = 128u;
    std::vector<diffuse_gpu::GpuSubCell> gpu_sc;
    std::vector<diffuse_gpu::GpuWorkTile> work_tiles;
    std::vector<uint32_t> t1_slots;
    std::vector<float> t1_dists;
    std::vector<uint32_t> t2_slots;
    std::vector<Vec3f> group_xyz;
    std::vector<uint32_t> group_orig_idx;

    size_t total_pts = 0, total_t1 = 0, total_t2 = 0;
    for (const uint32_t sid : group_subcell_ids) {
      total_pts += subcells[sid].pt_count;
      total_t1 += subcells[sid].t1_views.size();
      total_t2 += subcells[sid].t2_views.size();
    }
    if (total_pts == 0)
      return;
    if (total_pts > std::numeric_limits<uint32_t>::max() ||
        total_t1 > std::numeric_limits<uint32_t>::max() ||
        total_t2 > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("GPU diffuse recolor dispatch exceeds uint32_t index limits");
    }

    gpu_sc.reserve(group_subcell_ids.size());
    t1_slots.reserve(total_t1);
    t1_dists.reserve(total_t1);
    t2_slots.reserve(total_t2);
    work_tiles.reserve((total_pts + kBlockPts - 1u) / kBlockPts + group_subcell_ids.size());

    const Vec3f* xyz_ptr = sorted_xyz.data();
    const uint32_t* orig_ptr = sorted_orig_idx.data();
    if (!is_full_ordered_batch) {
      group_xyz.resize(total_pts);
      group_orig_idx.resize(total_pts);
      xyz_ptr = group_xyz.data();
      orig_ptr = group_orig_idx.data();
    }

    uint32_t pt_cursor = 0;
    for (uint32_t local_sid = 0; local_sid < group_subcell_ids.size(); ++local_sid) {
      const auto& sc = subcells[group_subcell_ids[local_sid]];
      diffuse_gpu::GpuSubCell gsc{};
      gsc.t1_begin = static_cast<uint32_t>(t1_slots.size());
      for (size_t i = 0; i < sc.t1_views.size(); ++i) {
        const uint32_t k = sc.t1_views[i];
        t1_slots.push_back(view_slot_map ? view_slot_map[k] : k);
        t1_dists.push_back(sc.t1_dists[i]);
      }
      gsc.t1_end = static_cast<uint32_t>(t1_slots.size());
      gsc.t2_begin = static_cast<uint32_t>(t2_slots.size());
      for (const uint32_t k : sc.t2_views)
        t2_slots.push_back(view_slot_map ? view_slot_map[k] : k);
      gsc.t2_end = static_cast<uint32_t>(t2_slots.size());
      gpu_sc.push_back(gsc);

      uint32_t base_pt = sc.pt_begin;
      if (!is_full_ordered_batch) {
        base_pt = pt_cursor;
        std::memcpy(group_xyz.data() + pt_cursor, sorted_xyz.data() + sc.pt_begin,
                    size_t(sc.pt_count) * sizeof(Vec3f));
        std::memcpy(group_orig_idx.data() + pt_cursor, sorted_orig_idx.data() + sc.pt_begin,
                    size_t(sc.pt_count) * sizeof(uint32_t));
        pt_cursor += sc.pt_count;
      }
      for (uint32_t off = 0; off < sc.pt_count; off += kBlockPts) {
        const uint32_t cnt = std::min(kBlockPts, sc.pt_count - off);
        work_tiles.push_back({local_sid, base_pt + off, cnt, 0u});
      }
    }

    out_rgb.resize(total_pts * 3u);
    out_status.resize(total_pts);
    gpu->RecolorBatch(xyz_ptr, static_cast<uint32_t>(total_pts), gpu_sc.data(),
                      static_cast<uint32_t>(gpu_sc.size()), work_tiles.data(),
                      static_cast<uint32_t>(work_tiles.size()), t1_slots.data(), t1_dists.data(),
                      static_cast<uint32_t>(t1_slots.size()), t2_slots.data(),
                      static_cast<uint32_t>(t2_slots.size()), out_rgb.data(), out_status.data());

    // Parallel scatter RGB back to strided vertex array; serial reduction of status stats.
    ParallelFor(total_pts, workers, 4096, [&](size_t i) {
      if (out_status[i] != 0u) {
        uint8_t* dst = batch_verts + size_t(orig_ptr[i]) * stride + rgb_offset;
        dst[0] = out_rgb[i * 3u + 0u];
        dst[1] = out_rgb[i * 3u + 1u];
        dst[2] = out_rgb[i * 3u + 2u];
      }
    });
    for (size_t i = 0; i < total_pts; ++i) {
      const uint8_t st = out_status[i];
      if (st != 0u) {
        ++recolored_points;
        if ((st & diffuse_gpu::kStatusTwoViewBit) != 0u)
          ++recolored_two_view;
        const uint32_t nv = std::min<uint32_t>(uint32_t(st & 0x7Fu), 64u);
        ++view_hist[nv];
      } else {
        ++fallback_points;
      }
    }
  }

  void RecolorStridedRange(uint8_t* verts, size_t count, size_t stride, size_t rgb_offset,
                           uint64_t& recolored_points, uint64_t& fallback_points,
                           uint64_t& recolored_two_view, std::vector<uint32_t>& view_hist,
                           uint64_t& cpu_fallback_points) {
    if (count == 0)
      return;
    if (ctx.views.empty()) {
      fallback_points += count;
      return;
    }
    if (force_cpu || !gpu || gpu->SlotCapacity() == 0) {
      RecolorStridedRangeCpu(ctx, model, motion, verts, count, stride, rgb_offset, nullptr,
                             workers, recolored_points, fallback_points, recolored_two_view,
                             view_hist);
      return;
    }

    constexpr size_t kGpuMaxBatchPts = 1048576u;
    // Cap per-dispatch CSR candidate index tables at 16M entries (<= 192 MiB total VRAM for
    // d_t1_slots + d_t1_dists + d_t2_slots) so sparse mega-scenes stay strictly VRAM-bounded.
    constexpr size_t kMaxGroupCandEntries = 16ULL << 20;
    constexpr uint32_t kInvalidLocalCell = std::numeric_limits<uint32_t>::max();
    constexpr double kSubCellM = double(diffuse_gpu::kSubCellSizeM);
    constexpr double kHalfDiagM = double(diffuse_gpu::kSubCellHalfDiagM);
    constexpr double kT1MaxCenterDist = 25.0 + kHalfDiagM + 0.05;
    constexpr double kT2MinCenterDist = 25.0 - kHalfDiagM - 0.05;
    constexpr double kT2MaxCenterDist = 50.0 + kHalfDiagM + 0.05;
    constexpr double kFwdSlack = 1.25 * kHalfDiagM;

    for (size_t batch_off = 0; batch_off < count; batch_off += kGpuMaxBatchPts) {
      const size_t n = std::min(kGpuMaxBatchPts, count - batch_off);
      uint8_t* batch_verts = verts + batch_off * stride;

      // Step 1: Parallel 2.5 m sub-cell bucketing without atomic contention.
      const int n_threads = std::min(workers, std::max(1, int(n / 8192u)));
      struct ThreadBucket {
        std::unordered_map<ViewCellKey, uint32_t, ViewCellHash> map;
        std::vector<ViewCellKey> keys;
        std::vector<uint32_t> counts;
        std::vector<uint32_t> global_id;
        std::vector<uint32_t> write_cursor;
        uint64_t invalid_points = 0;
      };
      std::vector<ThreadBucket> tb(static_cast<size_t>(n_threads));
      std::vector<uint32_t> pt_local_id(n, kInvalidLocalCell);

      ParallelFor(size_t(n_threads), n_threads, 1, [&](size_t t) {
        const size_t begin = (n * t) / size_t(n_threads);
        const size_t end = (n * (t + 1)) / size_t(n_threads);
        auto& b = tb[t];
        b.map.reserve(2048);
        for (size_t i = begin; i < end; ++i) {
          float xyz[3]{};
          std::memcpy(xyz, batch_verts + i * stride, 12);
          if (!IsValidDiffuseCoord(xyz)) {
            ++b.invalid_points;
            continue;
          }
          const ViewCellKey key{int64_t(std::floor(double(xyz[0]) / kSubCellM)),
                                int64_t(std::floor(double(xyz[1]) / kSubCellM)),
                                int64_t(std::floor(double(xyz[2]) / kSubCellM))};
          auto [it, inserted] = b.map.emplace(key, uint32_t(b.keys.size()));
          if (inserted) {
            b.keys.push_back(key);
            b.counts.push_back(1u);
          } else {
            ++b.counts[it->second];
          }
          pt_local_id[i] = it->second;
        }
      });

      uint64_t batch_invalid = 0;
      for (int t = 0; t < n_threads; ++t)
        batch_invalid += tb[size_t(t)].invalid_points;
      fallback_points += batch_invalid;
      const size_t valid_n = n - size_t(batch_invalid);
      if (valid_n == 0)
        continue;

      std::unordered_map<ViewCellKey, uint32_t, ViewCellHash> global_map;
      global_map.reserve(4096);
      std::vector<SubCellWork> subcells;
      subcells.reserve(4096);
      for (int t = 0; t < n_threads; ++t) {
        auto& b = tb[size_t(t)];
        b.global_id.resize(b.keys.size());
        for (size_t li = 0; li < b.keys.size(); ++li) {
          auto [it, inserted] = global_map.emplace(b.keys[li], uint32_t(subcells.size()));
          if (inserted) {
            SubCellWork sc{};
            sc.key = b.keys[li];
            sc.pt_count = b.counts[li];
            subcells.push_back(std::move(sc));
          } else {
            subcells[it->second].pt_count += b.counts[li];
          }
          b.global_id[li] = it->second;
        }
      }

      // Deterministic spatial order (good for LRU locality when paging across sub-cells).
      std::vector<uint32_t> order(subcells.size());
      for (uint32_t i = 0; i < subcells.size(); ++i)
        order[i] = i;
      std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const auto& ka = subcells[a].key;
        const auto& kb = subcells[b].key;
        if (ka.x != kb.x)
          return ka.x < kb.x;
        if (ka.y != kb.y)
          return ka.y < kb.y;
        return ka.z < kb.z;
      });
      std::vector<SubCellWork> ordered_subcells(subcells.size());
      std::vector<uint32_t> inv_order(subcells.size());
      uint32_t running_pt = 0;
      for (uint32_t ni = 0; ni < order.size(); ++ni) {
        ordered_subcells[ni] = std::move(subcells[order[ni]]);
        ordered_subcells[ni].pt_begin = running_pt;
        running_pt += ordered_subcells[ni].pt_count;
        inv_order[order[ni]] = ni;
      }
      subcells.swap(ordered_subcells);

      std::vector<uint32_t> cell_running(subcells.size());
      for (size_t s = 0; s < subcells.size(); ++s)
        cell_running[s] = subcells[s].pt_begin;
      for (int t = 0; t < n_threads; ++t) {
        auto& b = tb[size_t(t)];
        b.write_cursor.resize(b.keys.size());
        for (size_t li = 0; li < b.keys.size(); ++li) {
          const uint32_t gid = inv_order[b.global_id[li]];
          b.write_cursor[li] = cell_running[gid];
          cell_running[gid] += b.counts[li];
        }
      }

      sorted_xyz.resize(valid_n);
      sorted_orig_idx.resize(valid_n);
      ParallelFor(size_t(n_threads), n_threads, 1, [&](size_t t) {
        const size_t begin = (n * t) / size_t(n_threads);
        const size_t end = (n * (t + 1)) / size_t(n_threads);
        auto& cursors = tb[t].write_cursor;
        for (size_t i = begin; i < end; ++i) {
          const uint32_t local_id = pt_local_id[i];
          if (local_id == kInvalidLocalCell)
            continue;
          const uint32_t dst = cursors[local_id]++;
          float xyz[3]{};
          std::memcpy(xyz, batch_verts + i * stride, 12);
          sorted_xyz[dst] = {xyz[0], xyz[1], xyz[2]};
          sorted_orig_idx[dst] = static_cast<uint32_t>(i);
        }
      });

      // Step 2: Parallel candidate view list build per non-empty 2.5 m sub-cell.
      ParallelFor(subcells.size(), workers, 8, [&](size_t s) {
        auto& sc = subcells[s];
        const Eigen::Vector3d center((double(sc.key.x) + 0.5) * kSubCellM,
                                     (double(sc.key.y) + 0.5) * kSubCellM,
                                     (double(sc.key.z) + 0.5) * kSubCellM);
        // 25.0 m / 2.5 m = 10 exactly, so every point in this sub-cell shares the same 25 m cell.
        const int64_t gx = FloorDiv10(sc.key.x);
        const int64_t gy = FloorDiv10(sc.key.y);
        const int64_t gz = FloorDiv10(sc.key.z);

        struct Cand {
          float dist;
          uint32_t k;
        };
        std::vector<Cand> t1, t2;
        for (int64_t dz = -2; dz <= 2; ++dz) {
          for (int64_t dy = -2; dy <= 2; ++dy) {
            for (int64_t dx = -2; dx <= 2; ++dx) {
              const auto it = ctx.view_grid.find({gx + dx, gy + dy, gz + dz});
              if (it == ctx.view_grid.end())
                continue;
              const bool in_t1_ring =
                  (std::abs(dx) <= 1 && std::abs(dy) <= 1 && std::abs(dz) <= 1);
              for (const uint32_t k : it->second) {
                const auto& v = ctx.views[k];
                const Eigen::Vector3d diff = v.center - center;
                const double d = diff.norm();
                if (d > kT2MaxCenterDist)
                  continue;
                // Conservative forward-hemisphere bound: zero false negatives for all X in sub-cell.
                if ((-diff).dot(v.fwd) <= 0.18 * d - kFwdSlack)
                  continue;
                if (in_t1_ring && d <= kT1MaxCenterDist)
                  t1.push_back({float(d), k});
                if (d >= kT2MinCenterDist)
                  t2.push_back({float(d), k});
              }
            }
          }
        }
        auto cmp = [](const Cand& a, const Cand& b) {
          return a.dist != b.dist ? a.dist < b.dist : a.k < b.k;
        };
        std::sort(t1.begin(), t1.end(), cmp);
        std::sort(t2.begin(), t2.end(), cmp);
        sc.t1_views.resize(t1.size());
        sc.t1_dists.resize(t1.size());
        for (size_t i = 0; i < t1.size(); ++i) {
          sc.t1_views[i] = t1[i].k;
          sc.t1_dists[i] = t1[i].dist;
        }
        sc.t2_views.resize(t2.size());
        for (size_t i = 0; i < t2.size(); ++i)
          sc.t2_views[i] = t2[i].k;
      });

      // Step 3: Dispatch to GPU (fast path: all views resident; paged path: LRU groups).
      // Both paths enforce kMaxGroupCandEntries so candidate CSR VRAM stays strictly bounded.
      if (gpu->AllViewsFit()) {
        size_t total_t1 = 0, total_t2 = 0;
        for (const auto& sc : subcells) {
          total_t1 += sc.t1_views.size();
          total_t2 += sc.t2_views.size();
        }
        if (total_t1 <= kMaxGroupCandEntries && total_t2 <= kMaxGroupCandEntries) {
          std::vector<uint32_t> all_ids(subcells.size());
          for (uint32_t s = 0; s < subcells.size(); ++s)
            all_ids[s] = s;
          DispatchSubCellGroupGpu(subcells, all_ids, /*is_full_ordered_batch=*/true, nullptr,
                                  batch_verts, stride, rgb_offset, recolored_points,
                                  fallback_points, recolored_two_view, view_hist);
        } else {
          std::vector<uint32_t> group_subcells;
          size_t group_t1 = 0, group_t2 = 0;
          auto flush_fast_group = [&]() {
            if (group_subcells.empty())
              return;
            DispatchSubCellGroupGpu(subcells, group_subcells, /*is_full_ordered_batch=*/false,
                                    nullptr, batch_verts, stride, rgb_offset, recolored_points,
                                    fallback_points, recolored_two_view, view_hist);
            group_subcells.clear();
            group_t1 = 0;
            group_t2 = 0;
          };
          for (uint32_t s = 0; s < subcells.size(); ++s) {
            const auto& sc = subcells[s];
            if (!group_subcells.empty() &&
                (group_t1 + sc.t1_views.size() > kMaxGroupCandEntries ||
                 group_t2 + sc.t2_views.size() > kMaxGroupCandEntries)) {
              flush_fast_group();
            }
            group_subcells.push_back(s);
            group_t1 += sc.t1_views.size();
            group_t2 += sc.t2_views.size();
          }
          flush_fast_group();
        }
      } else {
        const uint32_t cap = gpu->SlotCapacity();
        std::vector<uint32_t> view_stamp(ctx.views.size(), 0u);
        uint32_t stamp = 0u;
        std::vector<uint32_t> group_subcells;
        std::vector<uint32_t> group_views;
        std::vector<uint32_t> cell_unique_views;
        std::vector<uint32_t> view_slot_map(ctx.views.size(), 0u);
        std::vector<uint32_t> cpu_fallback_indices;
        size_t group_t1 = 0, group_t2 = 0;

        auto flush_group = [&]() {
          if (group_subcells.empty())
            return;
          EnsureViewsResidentLru(group_views);
          for (const uint32_t k : group_views)
            view_slot_map[k] = static_cast<uint32_t>(view_to_slot[k]);
          DispatchSubCellGroupGpu(subcells, group_subcells, /*is_full_ordered_batch=*/false,
                                  view_slot_map.data(), batch_verts, stride, rgb_offset,
                                  recolored_points, fallback_points, recolored_two_view, view_hist);
          group_subcells.clear();
          group_views.clear();
          group_t1 = 0;
          group_t2 = 0;
        };

        std::vector<uint32_t> cell_stamp(ctx.views.size(), 0u);
        uint32_t cstamp = 0u;
        for (uint32_t s = 0; s < subcells.size(); ++s) {
          const auto& sc = subcells[s];
          cell_unique_views.clear();
          ++cstamp;
          for (const uint32_t k : sc.t1_views) {
            if (cell_stamp[k] != cstamp) {
              cell_stamp[k] = cstamp;
              cell_unique_views.push_back(k);
            }
          }
          for (const uint32_t k : sc.t2_views) {
            if (cell_stamp[k] != cstamp) {
              cell_stamp[k] = cstamp;
              cell_unique_views.push_back(k);
            }
          }

          if (cell_unique_views.size() > cap) {
            // Extreme case: a single 2.5 m sub-cell references more views than fit in VRAM.
            // Aggregate into one batch-end CPU pass instead of dispatching per sub-cell.
            const uint32_t* idx_begin = sorted_orig_idx.data() + sc.pt_begin;
            cpu_fallback_indices.insert(cpu_fallback_indices.end(), idx_begin,
                                        idx_begin + sc.pt_count);
            continue;
          }

          if (group_subcells.empty()) {
            ++stamp;
          }
          size_t added = 0;
          for (const uint32_t k : cell_unique_views) {
            if (view_stamp[k] != stamp)
              ++added;
          }
          if (!group_subcells.empty() &&
              (group_views.size() + added > cap ||
               group_t1 + sc.t1_views.size() > kMaxGroupCandEntries ||
               group_t2 + sc.t2_views.size() > kMaxGroupCandEntries)) {
            flush_group();
            ++stamp;
          }
          for (const uint32_t k : cell_unique_views) {
            if (view_stamp[k] != stamp) {
              view_stamp[k] = stamp;
              group_views.push_back(k);
            }
          }
          group_subcells.push_back(s);
          group_t1 += sc.t1_views.size();
          group_t2 += sc.t2_views.size();
        }
        flush_group();

        if (!cpu_fallback_indices.empty()) {
          cpu_fallback_points += cpu_fallback_indices.size();
          RecolorStridedRangeCpu(ctx, model, motion, batch_verts, cpu_fallback_indices.size(),
                                 stride, rgb_offset, cpu_fallback_indices.data(), workers,
                                 recolored_points, fallback_points, recolored_two_view, view_hist);
        }
      }
    }
  }
};

DiffuseRecolorer::DiffuseRecolorer(const Reconstruction& model, const ShutterMotion* motion,
                                   const fs::path& diffuse_views_path, int workers,
                                   uint32_t max_gpu_view_slots_override, bool force_cpu)
    : impl_(std::make_unique<Impl>(model, motion, diffuse_views_path, workers,
                                   max_gpu_view_slots_override, force_cpu)) {}

DiffuseRecolorer::~DiffuseRecolorer() = default;

Json DiffuseRecolorer::RecolorPlyBuffer(std::vector<uint8_t>& vertices_buf, uint64_t vertex_count,
                                        const fs::path& ply_path) {
  if (vertices_buf.size() != size_t(vertex_count) * 27ULL)
    throw std::runtime_error("Unexpected PLY buffer size in RecolorPlyDiffuseBuffer");
  const auto started = Clock::now();
  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  uint64_t recolored_two_view = 0;
  uint64_t cpu_fallback_points = 0;
  std::vector<uint32_t> view_hist(65, 0);
  if (vertex_count > 0)
    impl_->RecolorStridedRange(vertices_buf.data(), size_t(vertex_count), 27u, 24u,
                               recolored_points, fallback_points, recolored_two_view, view_hist,
                               cpu_fallback_points);

  fs::create_directories(ply_path.parent_path());
  auto pending = ply_path;
  pending += ".recolor.pending";
  PendingFileCleanup pending_cleanup{pending, true};
  {
    const std::string header =
        "ply\nformat binary_little_endian 1.0\nelement vertex " + std::to_string(vertex_count) +
        "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty "
        "float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar "
        "blue\nend_header\n";
    std::vector<char> io_buf(4ULL << 20);
    std::ofstream out;
    out.open(pending, std::ios::binary);
    if (!out)
      throw std::runtime_error("Cannot create recolored PLY: " + pending.u8string());
    out.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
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
  pending_cleanup.active = false;
  return BuildRecolorSummary("Diffuse PLY recolor", vertex_count, recolored_points, fallback_points,
                             recolored_two_view, view_hist, Seconds(started), impl_->BackendName(),
                             cpu_fallback_points);
}

Json DiffuseRecolorer::RecolorPlyFile(const fs::path& ply_path) {
  const auto started = Clock::now();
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
  uint64_t cpu_fallback_points = 0;
  std::vector<uint32_t> view_hist(65, 0);

  constexpr uint64_t kChunkVertices = 1048576ULL;
  std::vector<uint8_t> chunk_buf;
  for (uint64_t offset = 0; offset < vertex_count; offset += kChunkVertices) {
    const uint64_t count = std::min(kChunkVertices, vertex_count - offset);
    chunk_buf.resize(size_t(count) * 27u);

    ply.seekg(data_offset + std::streamoff(offset * 27ULL));
    ply.read(reinterpret_cast<char*>(chunk_buf.data()), std::streamsize(chunk_buf.size()));
    if (!ply)
      throw std::runtime_error("Failed to read PLY chunk in RecolorPlyDiffuse");

    impl_->RecolorStridedRange(chunk_buf.data(), size_t(count), 27u, 24u, recolored_points,
                               fallback_points, recolored_two_view, view_hist, cpu_fallback_points);

    ply.seekp(data_offset + std::streamoff(offset * 27ULL));
    ply.write(reinterpret_cast<const char*>(chunk_buf.data()), std::streamsize(chunk_buf.size()));
    if (!ply)
      throw std::runtime_error("Failed to write recolored PLY chunk");
  }

  ply.flush();
  ply.close();
  VerifyInitializationPly(ply_path, vertex_count);
  return BuildRecolorSummary("Diffuse PLY recolor", vertex_count, recolored_points, fallback_points,
                             recolored_two_view, view_hist, Seconds(started), impl_->BackendName(),
                             cpu_fallback_points);
}

Json DiffuseRecolorer::RecolorInitShards(const fs::path& shards_dir) {
  const auto started = Clock::now();
  InitShardIndex idx = VerifyInitShards(shards_dir);

  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  uint64_t recolored_two_view = 0;
  uint64_t cpu_fallback_points = 0;
  std::vector<uint32_t> view_hist(65, 0);

  constexpr uint64_t kChunkVertices = 2097152ULL;
  std::vector<uint8_t> raw15;
  std::vector<char> in_io(4ULL << 20);
  std::vector<char> out_io(4ULL << 20);
  for (size_t ti = 0; ti < idx.tiles.size(); ++ti) {
    const auto& t = idx.tiles[ti];
    const fs::path tile_path = shards_dir / InitShardTileFilename(t.gx, t.gy);
    fs::path pending = tile_path;
    pending += ".recolor.pending";
    PendingFileCleanup pending_cleanup{pending, true};
    {
      std::ifstream in;
      in.open(tile_path, std::ios::binary);
      std::ofstream out;
      out.open(pending, std::ios::binary | std::ios::trunc);
      if (!in || !out)
        throw std::runtime_error("Cannot open init shard for diffuse recoloring: " +
                                 tile_path.u8string());
      in.rdbuf()->pubsetbuf(in_io.data(), std::streamsize(in_io.size()));
      out.rdbuf()->pubsetbuf(out_io.data(), std::streamsize(out_io.size()));
      uint64_t remaining = t.point_count;
      while (remaining > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunkVertices, remaining));
        raw15.resize(n * kInitShardRecordBytes);
        if (!in.read(reinterpret_cast<char*>(raw15.data()),
                     static_cast<std::streamsize>(raw15.size())))
          throw std::runtime_error("Failed reading init shard chunk in RecolorInitShardsDiffuse");
        impl_->RecolorStridedRange(raw15.data(), n, kInitShardRecordBytes, 12u, recolored_points,
                                   fallback_points, recolored_two_view, view_hist,
                                   cpu_fallback_points);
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
  return BuildRecolorSummary("Diffuse init shards recolor", idx.total_points, recolored_points,
                             fallback_points, recolored_two_view, view_hist, Seconds(started),
                             impl_->BackendName(), cpu_fallback_points);
}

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
  DiffuseRecolorer recolorer(model, motion, diffuse_views_path, workers);
  return recolorer.RecolorPlyBuffer(vertices_buf, vertex_count, ply_path);
}

Json RecolorPlyDiffuse(const fs::path& ply_path, const Reconstruction& model,
                       const ShutterMotion* motion, const fs::path& diffuse_views_path,
                       int workers) {
  DiffuseRecolorer recolorer(model, motion, diffuse_views_path, workers);
  return recolorer.RecolorPlyFile(ply_path);
}

Json RecolorInitShardsDiffuse(const fs::path& shards_dir, const Reconstruction& model,
                              const ShutterMotion* motion, const fs::path& diffuse_views_path,
                              int workers) {
  DiffuseRecolorer recolorer(model, motion, diffuse_views_path, workers);
  return recolorer.RecolorInitShards(shards_dir);
}
}  // namespace geosun
