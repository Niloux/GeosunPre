#include "geometry/photometric.h"
#include "core/image_ops.h"
#include "io/cache.h"
#include "io/crop.h"
#include "io/las.h"
#include "sfm/shutter.h"
#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <unordered_map>

namespace geosun {
namespace {
constexpr double kMaxFovRad = 80.0 * Pi / 180.0;
constexpr double kVigMinGain = 0.40;
constexpr double kVigMaxGain = 1.05;
constexpr double kMinSrgb = 0.12;
constexpr double kMaxSrgb = 0.76;
constexpr double kMaxSeedGrad = 0.10;
constexpr double kMaxTrackGrad = 0.12;
constexpr double kMinViewCos = 0.35;
constexpr double kLasVoxelSizeM = 0.20;
constexpr double kLasMaxProjectDistM = 15.0;
constexpr double kLasMaxViewAngleCos = 0.4226;  // cos(65 deg)
constexpr size_t kMaxLasSeedsPerBandPerImage = 100;
constexpr size_t kMaxLasSeedsTotal = 25000;
constexpr size_t kMaxLasTrackObs = 20;
constexpr size_t kMaxSfmTracks = 15000;
constexpr double kSfmMaxReprojPx = 2.0;
constexpr double kHoldoutBlockM = 1.0;
constexpr double kMaxProjRho = 0.99;
constexpr double kMinComponentShare = 0.90;
constexpr double kMaxHoldoutMedianEv = 0.18;
constexpr int kMinOuterObsOrder2 = 50;
constexpr int kMinOuterObsOrder3 = 200;
constexpr int kPass1Iters = 10;
constexpr int kPass2Iters = 12;
constexpr double kPass1HuberEv = 0.12;
constexpr double kPass2HuberEv = 0.08;
constexpr double kOutlierTrimEv = 0.40;
constexpr double kHoldoutOrderMarginEv = 0.002;
constexpr double kVigRegOrder2 = 1e-2;
constexpr double kVigRegOrder3 = 5e-2;
constexpr double kExifPriorWeight = 0.5;
constexpr double kExifMinValidShare = 0.90;
constexpr double kExifMinSpanEv = 0.25;
constexpr double kExifVerifyTrackMinSpanEv = 0.20;
constexpr size_t kExifVerifyMinTracks = 30;
constexpr double kExifPriorMinImproveRatio = 0.95;
constexpr double kExifResponseAlphaMin = 0.50;
constexpr double kExifResponseAlphaMax = 1.20;
constexpr double kExpSmoothMaxDtS = 2.5;
constexpr double kExpSmoothWeight = 0.25;
constexpr double kExpSmoothHuberEv = 0.15;
constexpr double kExpGlobalPrior = 1e-2;
constexpr int kWbSmoothIters = 5;
constexpr double kWbSmoothMaxDtS = 2.5;
constexpr double kWbSmoothWeight = 2.0;
constexpr double kWbSmoothHuberEv = 0.06;
constexpr double kWbGlobalPrior = 1e-3;
constexpr double kWbMaxAbsEv = 0.80;
constexpr double kKdeBandwidthEv = 0.35;
constexpr double kSafeMaxBrightenEv = 0.30;
constexpr double kSafeBrightenTargetLin = 0.92;
constexpr double kSafeMaxDarkenEv = 0.80;
constexpr double kSafeMinP50Srgb = 0.30;
constexpr double kSafeMinP10Srgb = 0.06;
constexpr double kSafeSatLoShare = 0.005;
constexpr double kSafeSatHiShare = 0.020;
constexpr double kPostClipLinThresh = 0.985;
constexpr double kPostDarkSatShiftEv = 0.25;
constexpr int kPostClipMinCompArea = 8;

inline double MedianOf(std::vector<double> v) {
  if (v.empty())
    return 0.0;
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  return v[mid];
}

inline double PercentileOf(std::vector<double> v, double frac) {
  if (v.empty())
    return 0.0;
  const size_t idx = std::min(v.size() - 1, size_t(std::floor(frac * double(v.size() - 1))));
  std::nth_element(v.begin(), v.begin() + idx, v.end());
  return v[idx];
}

inline uint64_t SplitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline bool IsHoldoutBlock(const Eigen::Vector3d& world) {
  const int64_t ix = int64_t(std::floor(world.x() / kHoldoutBlockM));
  const int64_t iy = int64_t(std::floor(world.y() / kHoldoutBlockM));
  const int64_t iz = int64_t(std::floor(world.z() / kHoldoutBlockM));
  const uint64_t h = SplitMix64(uint64_t(ix) * 73856093ULL ^ uint64_t(iy) * 19349663ULL ^
                                uint64_t(iz) * 83492791ULL);
  return (h % 10ULL) == 0ULL;
}

inline std::array<float, 3> SampleBilinearRgb(const Image& img, double u, double v) {
  const int x0 = int(std::floor(u)), y0 = int(std::floor(v));
  const float fx = float(u - x0), fy = float(v - y0);
  const float* r0 = img.Row<float>(y0);
  const float* r1 = img.Row<float>(y0 + 1);
  const float* p00 = r0 + 3 * x0;
  const float* p01 = p00 + 3;
  const float* p10 = r1 + 3 * x0;
  const float* p11 = p10 + 3;
  const float w00 = (1.f - fx) * (1.f - fy), w01 = fx * (1.f - fy), w10 = (1.f - fx) * fy,
              w11 = fx * fy;
  return {p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11,
          p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11,
          p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11};
}

bool ProjectWorldToGridPhoto(const Reconstruction& model, const ShutterMotion* motion,
                             const std::vector<Eigen::Matrix3d>& rotations,
                             const std::vector<Eigen::Vector3d>& translations,
                             const std::array<PhotometricCamGrid, 2>& grids, uint32_t j,
                             const Eigen::Vector3d& world, double& out_u, double& out_v,
                             double& out_dist, float& out_rho) {
  const uint32_t cid_j = model.images[j].camera;
  const auto& full_cam = model.cameras[cid_j];
  const auto& grid_j = grids[cid_j];
  const Eigen::Vector3d v = rotations[j] * world + translations[j];
  Eigen::Vector3d p = v;
  Eigen::Vector2d px;
  if (motion) {
    double s = 0.0;
    for (int it = 0; it < 2; ++it) {
      p = motion->Apply(j, cid_j, s, v);
      if (p.norm() <= 0.25)
        return false;
      px = full_cam.Project(p);
      s = motion->Fraction(full_cam, px);
    }
    p = motion->Apply(j, cid_j, s, v);
  }
  const double dist = p.norm();
  if (dist <= 0.25)
    return false;
  const double theta = std::acos(std::clamp(p.z() / dist, -1.0, 1.0));
  if (theta >= kMaxProjRho * kMaxFovRad)
    return false;
  px = full_cam.Project(p);
  out_u = px.x() * grid_j.scale_x - 0.5;
  out_v = px.y() * grid_j.scale_y - 0.5;
  if (out_u < 1.0 || out_u >= double(grid_j.width) - 2.0 || out_v < 1.0 ||
      out_v >= double(grid_j.height) - 2.0)
    return false;
  out_dist = dist;
  out_rho = float(theta / kMaxFovRad);
  return true;
}

struct TrackObs {
  uint32_t slot = 0;  // index into written (0..N-1)
  uint8_t cam = 0;    // 0 or 1
  float rho = 0.f;
  std::array<float, 3> log2_rgb{};
  bool active = true;
};

struct PhotometricTrack {
  bool holdout = false;
  bool from_las = true;
  std::vector<TrackObs> obs;
};

struct LasSeed {
  Eigen::Vector3d world = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
};

inline uint64_t VoxelKey(const Eigen::Vector3d& p) {
  const int64_t ix = int64_t(std::floor(p.x() / kLasVoxelSizeM)) + (1 << 20);
  const int64_t iy = int64_t(std::floor(p.y() / kLasVoxelSizeM)) + (1 << 20);
  const int64_t iz = int64_t(std::floor(p.z() / kLasVoxelSizeM)) + (1 << 20);
  return (uint64_t(ix & 0x1fffffLL) << 42) | (uint64_t(iy & 0x1fffffLL) << 21) |
         uint64_t(iz & 0x1fffffLL);
}

struct ViewCellKey {
  int64_t x = 0, y = 0, z = 0;
  bool operator==(const ViewCellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct ViewCellHash {
  size_t operator()(const ViewCellKey& k) const {
    uint64_t h = uint64_t(k.x) * 73856093ULL;
    h ^= uint64_t(k.y) * 19349663ULL;
    h ^= uint64_t(k.z) * 83492791ULL;
    return size_t(h);
  }
};

Eigen::Vector3d CamPointForPixel(const Camera& cam, const PhotometricCamGrid& grid,
                                 const ShutterMotion* motion, uint32_t img_id, uint32_t cid,
                                 int x, int y, double depth) {
  const size_t gidx = size_t(y) * size_t(grid.width) + size_t(x);
  const Eigen::Vector3d moved = grid.rays[gidx] * depth;
  if (!motion)
    return moved;
  const double s = motion->Fraction(cam, {(x + 0.5) / grid.scale_x, (y + 0.5) / grid.scale_y});
  return motion->Reference(img_id, cid, s, moved);
}

std::vector<PhotometricTrack> BuildPhotometricTracks(
    const Reconstruction& model, const ShutterMotion* motion, const std::vector<uint32_t>& written,
    const std::vector<int>& slot_of_image, const std::vector<Eigen::Matrix3d>& rotations,
    const std::vector<Eigen::Vector3d>& translations, const std::vector<Eigen::Vector3d>& centers,
    const std::array<PhotometricCamGrid, 2>& grids, const std::vector<PhotometricViewData>& views,
    int workers, size_t& out_las_tracks, size_t& out_sfm_tracks) {
  const float lin_min = SrgbToLin(float(kMinSrgb));
  const float lin_max = SrgbToLin(float(kMaxSrgb));
  const size_t n = written.size();

  // 1. Collect spatially-stratified LAS surface seeds across all registered images and radial bands.
  std::vector<std::vector<LasSeed>> per_image_seeds(n);
  ParallelFor(n, workers, 1, [&](size_t slot_i) {
    const uint32_t i = written[slot_i];
    const uint32_t cid = model.images[i].camera;
    const auto& cam = model.cameras[cid];
    const auto& grid = grids[cid];
    const auto& view = views[i];
    const Eigen::Matrix3d rt = rotations[i].transpose();

    std::array<std::vector<LasSeed>, 3> bands;
    for (int y = 1; y < grid.height - 1; ++y) {
      const uint8_t* mp = view.static_mask.Row<uint8_t>(y);
      const uint8_t* sp = view.depth_smooth.Row<uint8_t>(y);
      const float* gp = view.grad_srgb.Row<float>(y);
      const float* rp = view.rgb_lin.Row<float>(y);
      const float* dp = view.depth.Row<float>(y);
      const float* d_prev = view.depth.Row<float>(y - 1);
      const float* d_next = view.depth.Row<float>(y + 1);
      for (int x = 1; x < grid.width - 1; ++x) {
        if (!mp[x] || !sp[x] || gp[x] >= float(kMaxSeedGrad))
          continue;
        const size_t gidx = size_t(y) * size_t(grid.width) + size_t(x);
        const float rho = grid.rho[gidx];
        if (rho <= 0.f || rho >= float(kMaxProjRho))
          continue;
        const float* c = rp + 3 * x;
        if (std::min({c[0], c[1], c[2]}) <= lin_min || std::max({c[0], c[1], c[2]}) >= lin_max)
          continue;
        const float d0 = dp[x], dl = dp[x - 1], dr = dp[x + 1], du = d_prev[x], dd = d_next[x];
        if (d0 <= 0.35f || dl <= 0.35f || dr <= 0.35f || du <= 0.35f || dd <= 0.35f)
          continue;
        const Eigen::Vector3d p_c = CamPointForPixel(cam, grid, motion, i, cid, x, y, double(d0));
        const Eigen::Vector3d p_l = CamPointForPixel(cam, grid, motion, i, cid, x - 1, y, double(dl));
        const Eigen::Vector3d p_r = CamPointForPixel(cam, grid, motion, i, cid, x + 1, y, double(dr));
        const Eigen::Vector3d p_u = CamPointForPixel(cam, grid, motion, i, cid, x, y - 1, double(du));
        const Eigen::Vector3d p_d = CamPointForPixel(cam, grid, motion, i, cid, x, y + 1, double(dd));
        Eigen::Vector3d n_cam = (p_r - p_l).cross(p_d - p_u);
        const double nn = n_cam.norm();
        if (nn <= 1e-8)
          continue;
        n_cam /= nn;
        if (n_cam.dot(-p_c.normalized()) < 0.0)
          n_cam = -n_cam;
        if (n_cam.dot(-p_c.normalized()) < kMinViewCos)
          continue;
        const Eigen::Vector3d world = rt * (p_c - translations[i]);
        const Eigen::Vector3d n_world = (rt * n_cam).normalized();
        const int band = rho < 0.5f ? 0 : (rho < 0.8f ? 1 : 2);
        bands[band].push_back({world, n_world});
      }
    }
    auto& out = per_image_seeds[slot_i];
    for (int b = 0; b < 3; ++b) {
      const auto& src = bands[b];
      if (src.empty())
        continue;
      const size_t step = std::max<size_t>(1, src.size() / kMaxLasSeedsPerBandPerImage);
      for (size_t k = 0; k < src.size() && out.size() < 3 * kMaxLasSeedsPerBandPerImage; k += step)
        out.push_back(src[k]);
    }
  });

  // Deduplicate LAS seeds in 0.20 m world voxels (keeping up to 2 distinct surface orientations).
  std::unordered_map<uint64_t, std::array<LasSeed, 2>> voxel_map;
  std::unordered_map<uint64_t, uint8_t> voxel_cnt;
  voxel_map.reserve(32768);
  std::vector<LasSeed> all_seeds;
  all_seeds.reserve(32768);
  for (const auto& vec : per_image_seeds) {
    for (const auto& s : vec) {
      const uint64_t key = VoxelKey(s.world);
      uint8_t& cnt = voxel_cnt[key];
      if (cnt == 0) {
        voxel_map[key][0] = s;
        cnt = 1;
        all_seeds.push_back(s);
      } else if (cnt == 1 && voxel_map[key][0].normal.dot(s.normal) < 0.7) {
        voxel_map[key][1] = s;
        cnt = 2;
        all_seeds.push_back(s);
      }
    }
  }
  if (all_seeds.size() > kMaxLasSeedsTotal) {
    std::vector<LasSeed> thinned;
    thinned.reserve(kMaxLasSeedsTotal);
    const double step = double(all_seeds.size()) / double(kMaxLasSeedsTotal);
    for (size_t k = 0; k < kMaxLasSeedsTotal; ++k)
      thinned.push_back(all_seeds[size_t(double(k) * step)]);
    all_seeds = std::move(thinned);
  }

  // Project LAS seeds into nearby covisible frames to form multi-view photometric tracks.
  std::unordered_map<ViewCellKey, std::vector<uint32_t>, ViewCellHash> cam_grid;
  for (size_t slot_j = 0; slot_j < n; ++slot_j) {
    const Eigen::Vector3d& c = centers[written[slot_j]];
    const ViewCellKey key{int64_t(std::floor(c.x() / kLasMaxProjectDistM)),
                          int64_t(std::floor(c.y() / kLasMaxProjectDistM)),
                          int64_t(std::floor(c.z() / kLasMaxProjectDistM))};
    cam_grid[key].push_back(uint32_t(slot_j));
  }
  std::vector<PhotometricTrack> las_tracks(all_seeds.size());
  ParallelFor(all_seeds.size(), workers, 64, [&](size_t si) {
    const auto& seed = all_seeds[si];
    struct CandFrame {
      double dist = 0.0;
      uint32_t slot = 0;
    };
    std::vector<CandFrame> cands;
    const int64_t gx = int64_t(std::floor(seed.world.x() / kLasMaxProjectDistM));
    const int64_t gy = int64_t(std::floor(seed.world.y() / kLasMaxProjectDistM));
    const int64_t gz = int64_t(std::floor(seed.world.z() / kLasMaxProjectDistM));
    for (int64_t dz = -1; dz <= 1; ++dz)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dx = -1; dx <= 1; ++dx) {
          const auto it = cam_grid.find({gx + dx, gy + dy, gz + dz});
          if (it == cam_grid.end())
            continue;
          for (const uint32_t slot_j : it->second) {
            const uint32_t j = written[slot_j];
            const Eigen::Vector3d to_cam = centers[j] - seed.world;
            const double dist = to_cam.norm();
            if (dist <= 0.35 || dist >= kLasMaxProjectDistM)
              continue;
            if ((to_cam / dist).dot(seed.normal) < kLasMaxViewAngleCos)
              continue;
            cands.push_back({dist, slot_j});
          }
        }
    if (cands.size() < 2)
      return;
    std::sort(cands.begin(), cands.end(), [](const CandFrame& a, const CandFrame& b) {
      return a.dist != b.dist ? a.dist < b.dist : a.slot < b.slot;
    });
    std::vector<TrackObs> valid_obs;
    valid_obs.reserve(std::min<size_t>(cands.size(), kMaxLasTrackObs * 2));
    for (const auto& cf : cands) {
      const uint32_t j = written[cf.slot];
      const uint8_t cam_j = uint8_t(model.images[j].camera);
      const auto& view_j = views[j];
      double u = 0.0, v = 0.0, d_proj = 0.0;
      float rho_j = 0.f;
      if (!ProjectWorldToGridPhoto(model, motion, rotations, translations, grids, j, seed.world,
                                   u, v, d_proj, rho_j))
        continue;
      if (rho_j >= float(kMaxProjRho))
        continue;
      const int ui = int(std::lround(u)), vi = int(std::lround(v));
      if (!view_j.static_mask.At<uint8_t>(vi, ui))
        continue;
      const float d_j = view_j.depth.At<float>(vi, ui);
      if (d_j <= 0.30f || std::abs(d_proj - double(d_j)) > std::max(0.08, 0.05 * d_proj))
        continue;
      if (view_j.grad_srgb.At<float>(vi, ui) >= float(kMaxTrackGrad))
        continue;
      const auto c_lin = SampleBilinearRgb(view_j.rgb_lin, u, v);
      if (std::min({c_lin[0], c_lin[1], c_lin[2]}) <= lin_min ||
          std::max({c_lin[0], c_lin[1], c_lin[2]}) >= lin_max)
        continue;
      valid_obs.push_back(
          {cf.slot, cam_j, rho_j,
           {std::log2(c_lin[0]), std::log2(c_lin[1]), std::log2(c_lin[2])}, true});
    }
    if (valid_obs.size() < 2)
      return;
    // Keep up to kMaxLasTrackObs balanced across both lenses and radial bands.
    PhotometricTrack tr;
    tr.holdout = IsHoldoutBlock(seed.world);
    tr.from_las = true;
    if (valid_obs.size() <= kMaxLasTrackObs) {
      tr.obs = std::move(valid_obs);
    } else {
      std::array<std::vector<size_t>, 2> by_cam;
      for (size_t k = 0; k < valid_obs.size(); ++k)
        by_cam[valid_obs[k].cam].push_back(k);
      std::array<size_t, 2> quota{kMaxLasTrackObs / 2, kMaxLasTrackObs - kMaxLasTrackObs / 2};
      for (int c = 0; c < 2; ++c) {
        if (by_cam[c].size() < quota[c]) {
          const size_t deficit = quota[c] - by_cam[c].size();
          quota[c] = by_cam[c].size();
          quota[1 - c] = std::min(by_cam[1 - c].size(), quota[1 - c] + deficit);
        }
      }
      for (int c = 0; c < 2; ++c) {
        const auto& idx_list = by_cam[c];
        if (quota[c] == 0)
          continue;
        const double step = double(idx_list.size()) / double(quota[c]);
        for (size_t k = 0; k < quota[c]; ++k)
          tr.obs.push_back(valid_obs[idx_list[size_t(double(k) * step)]]);
      }
    }
    if (tr.obs.size() >= 2)
      las_tracks[si] = std::move(tr);
  });

  std::vector<PhotometricTrack> tracks;
  tracks.reserve(all_seeds.size() + kMaxSfmTracks);
  out_las_tracks = 0;
  for (auto& tr : las_tracks) {
    if (tr.obs.size() >= 2) {
      tracks.push_back(std::move(tr));
      ++out_las_tracks;
    }
  }

  // 2. Supplement with clean static SfM 3D point tracks (strong cross-lens & corridor/doorway ties).
  std::vector<const ModelPoint*> sfm_cands;
  sfm_cands.reserve(model.points.size());
  for (const auto& pt : model.points) {
    if (pt.track.size() >= 3 && std::isfinite(pt.error) && pt.error < kSfmMaxReprojPx)
      sfm_cands.push_back(&pt);
  }
  out_sfm_tracks = 0;
  if (!sfm_cands.empty()) {
    const size_t step = std::max<size_t>(1, sfm_cands.size() / kMaxSfmTracks);
    for (size_t pi = 0; pi < sfm_cands.size() && out_sfm_tracks < kMaxSfmTracks; pi += step) {
      const auto& pt = *sfm_cands[pi];
      PhotometricTrack tr;
      tr.holdout = IsHoldoutBlock(pt.xyz);
      tr.from_las = false;
      for (const auto& o : pt.track) {
        const int slot = slot_of_image[o.image];
        if (slot < 0)
          continue;
        const auto& img = model.images[o.image];
        if (o.feature >= img.pixels.size())
          continue;
        const uint8_t cid = uint8_t(img.camera);
        const auto& grid = grids[cid];
        const auto& view = views[o.image];
        const Eigen::Vector2d& px = img.pixels[o.feature];
        const double u = px.x() * grid.scale_x - 0.5;
        const double v = px.y() * grid.scale_y - 0.5;
        if (u < 1.0 || u >= double(grid.width) - 2.0 || v < 1.0 ||
            v >= double(grid.height) - 2.0)
          continue;
        const int ui = int(std::lround(u)), vi = int(std::lround(v));
        if (!view.static_mask.At<uint8_t>(vi, ui) ||
            view.grad_srgb.At<float>(vi, ui) >= float(kMaxTrackGrad))
          continue;
        const float rho = grid.rho[size_t(vi) * size_t(grid.width) + size_t(ui)];
        if (rho <= 0.f || rho >= float(kMaxProjRho))
          continue;
        const auto c_lin = SampleBilinearRgb(view.rgb_lin, u, v);
        if (std::min({c_lin[0], c_lin[1], c_lin[2]}) <= lin_min ||
            std::max({c_lin[0], c_lin[1], c_lin[2]}) >= lin_max)
          continue;
        tr.obs.push_back(
            {uint32_t(slot), cid, rho,
             {std::log2(c_lin[0]), std::log2(c_lin[1]), std::log2(c_lin[2])}, true});
      }
      if (tr.obs.size() >= 2) {
        tracks.push_back(std::move(tr));
        ++out_sfm_tracks;
      }
    }
  }
  return tracks;
}

struct ChannelSolution {
  std::vector<double> e;
  std::array<std::array<double, 3>, 2> vig{};
};

std::vector<std::pair<int, int>> BuildTemporalExposureEdges(const Reconstruction& model,
                                                            const std::vector<uint32_t>& written,
                                                            const std::vector<double>& seconds) {
  const size_t n = written.size();
  std::vector<std::pair<int, int>> edges;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<size_t> seq;
    seq.reserve(n);
    for (size_t s = 0; s < n; ++s) {
      if (model.images[written[s]].camera == cid)
        seq.push_back(s);
    }
    std::sort(seq.begin(), seq.end(), [&](size_t a, size_t b) {
      const double sa = seconds[written[a]];
      const double sb = seconds[written[b]];
      if (sa != sb)
        return sa < sb;
      return written[a] != written[b] ? written[a] < written[b] : a < b;
    });
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
      const double dt = std::abs(seconds[written[seq[i + 1]]] - seconds[written[seq[i]]]);
      if (dt <= kExpSmoothMaxDtS)
        edges.emplace_back(int(seq[i]), int(seq[i + 1]));
    }
  }
  return edges;
}

void ComputeExposureComponents(size_t n, const std::vector<PhotometricTrack>& tracks,
                               const std::vector<std::pair<int, int>>* temporal_edges,
                               std::vector<int>& out_obs_per_img,
                               std::vector<int>& out_comp_id,
                               std::vector<std::vector<int>>& out_components,
                               size_t& out_largest_idx,
                               std::vector<int>& out_comp_anchors) {
  std::vector<std::vector<int>> adj(n);
  out_obs_per_img.assign(n, 0);
  for (const auto& tr : tracks) {
    if (tr.holdout)
      continue;
    std::vector<uint32_t> active_slots;
    active_slots.reserve(tr.obs.size());
    for (const auto& o : tr.obs) {
      if (o.active)
        active_slots.push_back(o.slot);
    }
    if (active_slots.size() < 2)
      continue;
    for (size_t a = 0; a < active_slots.size(); ++a) {
      const uint32_t sa = active_slots[a];
      ++out_obs_per_img[sa];
      for (size_t b = a + 1; b < active_slots.size(); ++b) {
        const uint32_t sb = active_slots[b];
        if (sa != sb) {
          adj[sa].push_back(int(sb));
          adj[sb].push_back(int(sa));
        }
      }
    }
  }
  if (temporal_edges) {
    for (const auto& [u, v] : *temporal_edges) {
      adj[size_t(u)].push_back(v);
      adj[size_t(v)].push_back(u);
    }
  }

  out_comp_id.assign(n, -1);
  out_components.clear();
  std::vector<int> queue;
  for (size_t s = 0; s < n; ++s) {
    if (out_comp_id[s] >= 0)
      continue;
    const int cid = int(out_components.size());
    out_comp_id[s] = cid;
    queue.clear();
    queue.push_back(int(s));
    for (size_t head = 0; head < queue.size(); ++head) {
      const int u = queue[head];
      for (const int v : adj[size_t(u)]) {
        if (out_comp_id[size_t(v)] < 0) {
          out_comp_id[size_t(v)] = cid;
          queue.push_back(v);
        }
      }
    }
    out_components.push_back(queue);
  }
  out_largest_idx = 0;
  for (size_t c = 1; c < out_components.size(); ++c) {
    if (out_components[c].size() > out_components[out_largest_idx].size())
      out_largest_idx = c;
  }
  out_comp_anchors.clear();
  out_comp_anchors.reserve(out_components.size());
  for (const auto& comp : out_components) {
    int best = comp[0];
    for (const int s : comp) {
      if (out_obs_per_img[size_t(s)] > out_obs_per_img[size_t(best)])
        best = s;
    }
    out_comp_anchors.push_back(best);
  }
}

std::vector<int> FilterComponentAnchorsForExif(const std::vector<std::vector<int>>& components,
                                               const std::vector<int>& comp_anchors,
                                               bool exif_prior_active,
                                               const std::vector<uint8_t>& exif_valid) {
  std::vector<int> active_anchors;
  active_anchors.reserve(comp_anchors.size());
  for (size_t c = 0; c < components.size(); ++c) {
    const bool comp_has_exif =
        exif_prior_active &&
        std::any_of(components[c].begin(), components[c].end(),
                    [&](int s) { return exif_valid[size_t(s)] != 0; });
    if (!comp_has_exif)
      active_anchors.push_back(comp_anchors[c]);
  }
  return active_anchors;
}

// Solves log2(I_ch) = L_t + e_i + vig_c(rho) via exact per-track Schur complement Huber IRLS.
bool SolveChannelSchur(int ch, size_t n_imgs, const std::vector<PhotometricTrack>& tracks,
                       const std::vector<std::pair<int, int>>& temporal_edges,
                       const std::vector<int>& comp_anchors, const std::vector<int>& largest_comp,
                       const std::array<int, 2>& vig_order, bool exif_prior_active,
                       const std::vector<double>& exif_rel,
                       const std::vector<uint8_t>& exif_valid, int iters, double huber_delta,
                       ChannelSolution& sol) {
  const std::array<int, 2> v_base{int(n_imgs), int(n_imgs) + vig_order[0]};
  const int p_dim = int(n_imgs) + vig_order[0] + vig_order[1];
  if (sol.e.size() != n_imgs)
    sol.e.assign(n_imgs, 0.0);

  const bool use_dense = (p_dim <= 1200);
  Eigen::MatrixXd H_dense;
  Eigen::VectorXd rhs_dense;
  std::vector<Eigen::Triplet<double>> triplets;
  std::vector<std::vector<double>> obs_weights(tracks.size());
  for (size_t ti = 0; ti < tracks.size(); ++ti)
    obs_weights[ti].assign(tracks[ti].obs.size(), 1.0);
  std::vector<double> temp_weights(temporal_edges.size(), 1.0);

  auto vig_eval = [&](uint8_t cam, float rho) -> double {
    const int ord = vig_order[cam];
    if (ord == 0)
      return 0.0;
    const double r2 = double(rho) * double(rho);
    double v = sol.vig[cam][0] * r2 + sol.vig[cam][1] * r2 * r2;
    if (ord >= 3)
      v += sol.vig[cam][2] * r2 * r2 * r2;
    return v;
  };

  auto init_weights_from_state = [&]() {
    for (size_t ti = 0; ti < tracks.size(); ++ti) {
      const auto& tr = tracks[ti];
      if (tr.holdout)
        continue;
      int active_cnt = 0;
      for (const auto& o : tr.obs)
        if (o.active)
          ++active_cnt;
      if (active_cnt < 2)
        continue;
      double sum_wy = 0.0, sum_w = 0.0;
      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        const double w = obs_weights[ti][oi];
        sum_w += w;
        sum_wy += w * (double(o.log2_rgb[ch]) - sol.e[o.slot] - vig_eval(o.cam, o.rho));
      }
      if (sum_w <= 1e-12)
        continue;
      const double L_t = sum_wy / sum_w;
      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        const double res =
            std::abs(double(o.log2_rgb[ch]) - sol.e[o.slot] - vig_eval(o.cam, o.rho) - L_t);
        obs_weights[ti][oi] = res < huber_delta ? 1.0 : huber_delta / std::max(res, 1e-6);
      }
    }
    for (size_t ei = 0; ei < temporal_edges.size(); ++ei) {
      const auto [u, v] = temporal_edges[ei];
      const double diff = std::abs(sol.e[size_t(u)] - sol.e[size_t(v)]);
      temp_weights[ei] =
          diff < kExpSmoothHuberEv ? 1.0 : kExpSmoothHuberEv / std::max(diff, 1e-6);
    }
  };
  // If we already have a warm start (e.g., Pass 2), initialize Huber weights from it.
  bool warm = false;
  for (double ev : sol.e)
    if (ev != 0.0) {
      warm = true;
      break;
    }
  if (warm)
    init_weights_from_state();

  struct Entry {
    int col = 0;
    double val = 0.0;
  };
  std::vector<Entry> g_vec;
  g_vec.reserve(64);
  Eigen::VectorXd theta = Eigen::VectorXd::Zero(p_dim);

  for (int iter = 0; iter < iters; ++iter) {
    if (use_dense) {
      H_dense.setZero(p_dim, p_dim);
      rhs_dense.setZero(p_dim);
    } else {
      triplets.clear();
      triplets.reserve(tracks.size() * 64 + temporal_edges.size() * 4);
      rhs_dense.setZero(p_dim);
    }

    for (size_t ti = 0; ti < tracks.size(); ++ti) {
      const auto& tr = tracks[ti];
      if (tr.holdout)
        continue;
      double W_t = 0.0, Y_t = 0.0;
      int active_cnt = 0;
      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        ++active_cnt;
        const double w = obs_weights[ti][oi];
        W_t += w;
        Y_t += w * double(o.log2_rgb[ch]);
      }
      if (active_cnt < 2 || W_t <= 1e-12)
        continue;

      g_vec.clear();
      auto add_g = [&](int col, double v) {
        for (auto& e : g_vec) {
          if (e.col == col) {
            e.val += v;
            return;
          }
        }
        g_vec.push_back({col, v});
      };

      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        const double w = obs_weights[ti][oi];
        const double y = double(o.log2_rgb[ch]);
        const int ord = vig_order[o.cam];
        const double r2 = double(o.rho) * double(o.rho);
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        int cols[4] = {int(o.slot), 0, 0, 0};
        double vals[4] = {1.0, r2, r4, r6};
        const int k_dim = 1 + ord;
        for (int a = 0; a < ord; ++a)
          cols[1 + a] = v_base[o.cam] + a;

        for (int a = 0; a < k_dim; ++a) {
          add_g(cols[a], w * vals[a]);
          rhs_dense[cols[a]] += w * vals[a] * y;
          for (int b = 0; b < k_dim; ++b) {
            const double vv = w * vals[a] * vals[b];
            if (use_dense)
              H_dense(cols[a], cols[b]) += vv;
            else
              triplets.emplace_back(cols[a], cols[b], vv);
          }
        }
      }

      const double inv_W = 1.0 / W_t;
      const double y_over_w = Y_t * inv_W;
      for (const auto& ga : g_vec) {
        rhs_dense[ga.col] -= ga.val * y_over_w;
        for (const auto& gb : g_vec) {
          const double vv = -inv_W * ga.val * gb.val;
          if (use_dense)
            H_dense(ga.col, gb.col) += vv;
          else
            triplets.emplace_back(ga.col, gb.col, vv);
        }
      }
    }

    auto add_entry = [&](int r, int c, double v) {
      if (use_dense)
        H_dense(r, c) += v;
      else
        triplets.emplace_back(r, c, v);
    };
    auto add_diag = [&](int col, double v) { add_entry(col, col, v); };
    for (size_t ei = 0; ei < temporal_edges.size(); ++ei) {
      const double sw = kExpSmoothWeight * temp_weights[ei];
      const int u = temporal_edges[ei].first;
      const int v = temporal_edges[ei].second;
      add_entry(u, u, sw);
      add_entry(v, v, sw);
      add_entry(u, v, -sw);
      add_entry(v, u, -sw);
    }
    for (const int anchor : comp_anchors)
      add_diag(anchor, 1.0);
    for (size_t s = 0; s < n_imgs; ++s) {
      if (exif_prior_active && exif_valid[s]) {
        add_diag(int(s), kExifPriorWeight);
        rhs_dense[int(s)] += kExifPriorWeight * exif_rel[s];
      } else {
        add_diag(int(s), kExpGlobalPrior);
      }
    }
    for (int d = 0; d < p_dim; ++d)
      add_diag(d, 1e-6);
    for (int c = 0; c < 2; ++c) {
      if (vig_order[c] >= 2)
        add_diag(v_base[c] + 1, kVigRegOrder2);
      if (vig_order[c] >= 3)
        add_diag(v_base[c] + 2, kVigRegOrder3);
    }

    if (use_dense) {
      Eigen::LDLT<Eigen::MatrixXd> ldlt(H_dense);
      if (ldlt.info() != Eigen::Success)
        return false;
      theta = ldlt.solve(rhs_dense);
      if (!theta.allFinite())
        return false;
    } else {
      Eigen::SparseMatrix<double> mat(p_dim, p_dim);
      mat.setFromTriplets(triplets.begin(), triplets.end());
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
      solver.compute(mat);
      if (solver.info() != Eigen::Success)
        return false;
      theta = solver.solve(rhs_dense);
      if (solver.info() != Eigen::Success || !theta.allFinite())
        return false;
    }

    std::vector<double> lc_vals;
    lc_vals.reserve(largest_comp.size());
    for (const int s : largest_comp)
      lc_vals.push_back(theta[s]);
    const double med = MedianOf(std::move(lc_vals));
    for (size_t s = 0; s < n_imgs; ++s)
      sol.e[s] = std::clamp(theta[int(s)] - med, -12.0, 12.0);
    for (int c = 0; c < 2; ++c) {
      sol.vig[c] = {0.0, 0.0, 0.0};
      for (int a = 0; a < vig_order[c]; ++a)
        sol.vig[c][size_t(a)] = theta[v_base[c] + a];
    }

    if (iter + 1 < iters)
      init_weights_from_state();
  }
  return true;
}

bool VignettingInBounds(const std::array<double, 3>& coeffs, int order) {
  if (order == 0)
    return true;
  for (int i = 0; i <= 40; ++i) {
    const double rho = double(i) / 40.0;
    const double r2 = rho * rho;
    double lg = coeffs[0] * r2 + coeffs[1] * r2 * r2;
    if (order >= 3)
      lg += coeffs[2] * r2 * r2 * r2;
    const double v = std::exp2(lg);
    if (!std::isfinite(v) || v < kVigMinGain || v > kVigMaxGain)
      return false;
  }
  return true;
}

struct HoldoutMetrics {
  size_t lum_samples = 0;
  double lum_before_p50 = 0.0, lum_before_p90 = 0.0;
  double lum_after_p50 = 0.0, lum_after_p90 = 0.0;
  double edge_after_p50 = 0.0;
  double cross_rg_after_p50 = 0.0, cross_bg_after_p50 = 0.0;
};

HoldoutMetrics EvaluateHoldout(const std::vector<PhotometricTrack>& tracks,
                               const std::array<ChannelSolution, 3>& ch_sol,
                               const std::vector<double>& ev_slot,
                               const std::vector<std::array<double, 3>>& wb_slot,
                               const std::array<int, 2>& vig_order) {
  std::vector<double> lum_b, lum_a, edge_a, cross_rg, cross_bg;
  auto vig_log2 = [&](uint8_t cam, int ch, float rho) {
    const int ord = vig_order[cam];
    if (ord == 0)
      return 0.0;
    const double r2 = double(rho) * double(rho);
    double v = ch_sol[ch].vig[cam][0] * r2 + ch_sol[ch].vig[cam][1] * r2 * r2;
    if (ord >= 3)
      v += ch_sol[ch].vig[cam][2] * r2 * r2 * r2;
    return v;
  };
  for (const auto& tr : tracks) {
    if (!tr.holdout || tr.obs.size() < 2)
      continue;
    std::vector<double> raw_y, cor_y;
    std::array<std::vector<double>, 2> rg_cam, bg_cam;
    std::vector<float> rhos;
    for (const auto& o : tr.obs) {
      const double lr = std::exp2(double(o.log2_rgb[0]));
      const double lg = std::exp2(double(o.log2_rgb[1]));
      const double lb = std::exp2(double(o.log2_rgb[2]));
      const double raw_lum = std::log2(std::max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-6));
      raw_y.push_back(raw_lum);

      const double cr = lr / EvaluateVignettingGain(ch_sol[0].vig[o.cam], vig_order[o.cam], o.rho) *
                        wb_slot[o.slot][0];
      const double cg = lg / EvaluateVignettingGain(ch_sol[1].vig[o.cam], vig_order[o.cam], o.rho) *
                        wb_slot[o.slot][1];
      const double cb = lb / EvaluateVignettingGain(ch_sol[2].vig[o.cam], vig_order[o.cam], o.rho) *
                        wb_slot[o.slot][2];
      const double cor_lum =
          std::log2(std::max(0.2126 * cr + 0.7152 * cg + 0.0722 * cb, 1e-6)) - ev_slot[o.slot];
      cor_y.push_back(cor_lum);
      rhos.push_back(o.rho);

      const double log_rg =
          (double(o.log2_rgb[0]) - vig_log2(o.cam, 0, o.rho)) -
          (double(o.log2_rgb[1]) - vig_log2(o.cam, 1, o.rho)) +
          std::log2(std::max(wb_slot[o.slot][0] / wb_slot[o.slot][1], 1e-6));
      const double log_bg =
          (double(o.log2_rgb[2]) - vig_log2(o.cam, 2, o.rho)) -
          (double(o.log2_rgb[1]) - vig_log2(o.cam, 1, o.rho)) +
          std::log2(std::max(wb_slot[o.slot][2] / wb_slot[o.slot][1], 1e-6));
      rg_cam[o.cam].push_back(log_rg);
      bg_cam[o.cam].push_back(log_bg);
    }
    const double med_b = MedianOf(raw_y);
    const double med_a = MedianOf(cor_y);
    for (size_t k = 0; k < cor_y.size(); ++k) {
      lum_b.push_back(std::abs(raw_y[k] - med_b));
      const double err = std::abs(cor_y[k] - med_a);
      lum_a.push_back(err);
      if (rhos[k] >= 0.75f)
        edge_a.push_back(err);
    }
    if (!rg_cam[0].empty() && !rg_cam[1].empty()) {
      cross_rg.push_back(std::abs(MedianOf(rg_cam[0]) - MedianOf(rg_cam[1])));
      cross_bg.push_back(std::abs(MedianOf(bg_cam[0]) - MedianOf(bg_cam[1])));
    }
  }
  HoldoutMetrics m;
  m.lum_samples = lum_a.size();
  m.lum_before_p50 = PercentileOf(lum_b, 0.50);
  m.lum_before_p90 = PercentileOf(lum_b, 0.90);
  m.lum_after_p50 = PercentileOf(lum_a, 0.50);
  m.lum_after_p90 = PercentileOf(lum_a, 0.90);
  m.edge_after_p50 = PercentileOf(edge_a, 0.50);
  m.cross_rg_after_p50 = PercentileOf(cross_rg, 0.50);
  m.cross_bg_after_p50 = PercentileOf(cross_bg, 0.50);
  return m;
}

// Per-lens 1D temporal Huber smoothing of per-frame log2(R/G) and log2(B/G) chromaticity offsets.
std::vector<double> SmoothWbChannel(const Reconstruction& model, const std::vector<uint32_t>& written,
                                    const std::vector<double>& seconds,
                                    const std::vector<double>& raw_offset,
                                    const std::vector<int>& obs_counts) {
  const size_t n = written.size();
  std::vector<double> out = raw_offset;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<size_t> seq;
    seq.reserve(n);
    for (size_t s = 0; s < n; ++s)
      if (model.images[written[s]].camera == cid)
        seq.push_back(s);
    if (seq.empty())
      continue;
    std::sort(seq.begin(), seq.end(), [&](size_t a, size_t b) {
      const double sa = seconds[written[a]];
      const double sb = seconds[written[b]];
      if (sa != sb)
        return sa < sb;
      return written[a] != written[b] ? written[a] < written[b] : a < b;
    });
    const int k = int(seq.size());
    std::vector<double> hw(size_t(std::max(0, k - 1)), 1.0);
    std::vector<double> cur(k, 0.0);
    for (int i = 0; i < k; ++i)
      cur[i] = std::clamp(raw_offset[seq[i]], -kWbMaxAbsEv, kWbMaxAbsEv);

    for (int iter = 0; iter < kWbSmoothIters; ++iter) {
      Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(k, k);
      Eigen::VectorXd rhs = Eigen::VectorXd::Zero(k);
      for (int i = 0; i < k; ++i) {
        const size_t s = seq[i];
        const double dw = std::min(double(obs_counts[s]), 100.0);
        mat(i, i) += dw + kWbGlobalPrior;
        rhs[i] += dw * raw_offset[s];
        if (i + 1 < k) {
          const double dt = std::abs(seconds[written[seq[i + 1]]] - seconds[written[s]]);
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
      if (!sol.allFinite())
        break;
      for (int i = 0; i < k; ++i)
        cur[i] = std::clamp(sol[i], -kWbMaxAbsEv, kWbMaxAbsEv);
      for (int i = 0; i + 1 < k; ++i) {
        const double diff = std::abs(cur[i] - cur[i + 1]);
        hw[size_t(i)] =
            diff < kWbSmoothHuberEv ? 1.0 : kWbSmoothHuberEv / std::max(diff, 1e-6);
      }
    }
    for (int i = 0; i < k; ++i)
      out[seq[i]] = cur[i];
  }
  return out;
}

double ComputeKdeMode(const std::vector<double>& vals) {
  if (vals.empty())
    return 0.0;
  auto [it_min, it_max] = std::minmax_element(vals.begin(), vals.end());
  const double vmin = *it_min, vmax = *it_max;
  if (vmax - vmin <= 1e-6 || vals.size() < 2)
    return vmin;
  constexpr int kBins = 400;
  const double inv_2bw2 = 0.5 / (kKdeBandwidthEv * kKdeBandwidthEv);
  double best_score = -1.0, best_val = vmin;
  for (int b = 0; b < kBins; ++b) {
    const double g = vmin + (vmax - vmin) * (double(b) / double(kBins - 1));
    double score = 0.0;
    for (const double v : vals) {
      const double d = g - v;
      score += std::exp(-d * d * inv_2bw2);
    }
    if (score > best_score) {
      best_score = score;
      best_val = g;
    }
  }
  return best_val;
}
}  // namespace

double EvaluateVignettingGain(const std::array<double, 3>& coeffs, int order, double rho) {
  if (order <= 0)
    return 1.0;
  const double r2 = rho * rho;
  double lg = coeffs[0] * r2 + coeffs[1] * r2 * r2;
  if (order >= 3)
    lg += coeffs[2] * r2 * r2 * r2;
  return std::clamp(std::exp2(lg), kVigMinGain, kVigMaxGain);
}

PhotometricCalibration SolvePhotometricCalibration(
    const Scene& scene, const Reconstruction& model, const ShutterMotion* motion,
    const std::vector<uint32_t>& written, const std::vector<Eigen::Matrix3d>& rotations,
    const std::vector<Eigen::Vector3d>& translations, const std::vector<Eigen::Vector3d>& centers,
    const std::vector<double>& seconds, const std::array<PhotometricCamGrid, 2>& grids,
    const std::vector<PhotometricViewData>& views, int workers) {
  PhotometricCalibration cal;
  const size_t n_total = model.images.size();
  const size_t n = written.size();
  cal.exposure_ev.assign(n_total, 0.0);
  cal.pixel_ev_shift.assign(n_total, 0.0);
  cal.residual_ev.assign(n_total, 0.0);
  cal.exposure_valid.assign(n_total, 0);
  cal.wb_gains.assign(n_total, {1.0, 1.0, 1.0});
  cal.report = {{"calibrated", false},
                {"vignetting_order", {0, 0}},
                {"vignetting_coeffs_rgb", Json::array()},
                {"vignetting_edge_gain", Json::array()},
                {"exposure", {{"calibrated", false}}},
                {"white_balance", {{"calibrated", false}}},
                {"holdout", Json::object()},
                {"connectivity", Json::object()}};
  if (n < 2)
    return cal;

  std::vector<int> slot_of_image(n_total, -1);
  for (size_t s = 0; s < n; ++s)
    slot_of_image[written[s]] = int(s);

  size_t las_track_count = 0, sfm_track_count = 0;
  std::vector<PhotometricTrack> tracks =
      BuildPhotometricTracks(model, motion, written, slot_of_image, rotations, translations,
                             centers, grids, views, workers, las_track_count, sfm_track_count);

  // Count train/holdout, per-camera radial coverage, and build connectivity graph on train tracks.
  std::array<std::array<int, 3>, 2> radial_counts{};
  size_t train_track_count = 0, holdout_track_count = 0;
  for (const auto& tr : tracks) {
    if (tr.holdout) {
      ++holdout_track_count;
      continue;
    }
    ++train_track_count;
    for (const auto& oa : tr.obs) {
      const int band = oa.rho < 0.5f ? 0 : (oa.rho < 0.8f ? 1 : 2);
      ++radial_counts[oa.cam][band];
    }
  }

  std::vector<int> train_obs_per_img, comp_id, comp_anchors;
  std::vector<std::vector<int>> components;
  size_t largest_idx = 0;
  ComputeExposureComponents(n, tracks, nullptr, train_obs_per_img, comp_id, components, largest_idx,
                            comp_anchors);

  cal.report["connectivity"] = {{"total_images", n},
                                {"components", components.size()},
                                {"largest_component_images", components[largest_idx].size()},
                                {"las_tracks", las_track_count},
                                {"sfm_tracks", sfm_track_count},
                                {"train_tracks", train_track_count},
                                {"holdout_tracks", holdout_track_count},
                                {"radial_counts",
                                 {{radial_counts[0][0], radial_counts[0][1], radial_counts[0][2]},
                                  {radial_counts[1][0], radial_counts[1][1], radial_counts[1][2]}}}};

  const size_t min_comp_images = size_t(std::ceil(kMinComponentShare * double(n)));
  if (train_track_count < 16 || components[largest_idx].size() < min_comp_images) {
    Log("Photometric calibration skipped: insufficient connected tracks (" +
        std::to_string(components[largest_idx].size()) + "/" + std::to_string(n) + " images)");
    return cal;
  }

  std::array<int, 2> vig_order{3, 3};
  for (int c = 0; c < 2; ++c) {
    if (radial_counts[c][2] < kMinOuterObsOrder2)
      vig_order[c] = 0;
    else if (radial_counts[c][2] < kMinOuterObsOrder3)
      vig_order[c] = 2;
    else
      vig_order[c] = 3;
  }

  std::vector<uint8_t> cam_of_slot(n, 0);
  for (size_t s = 0; s < n; ++s)
    cam_of_slot[s] = uint8_t(model.images[written[s]].camera);
  const std::vector<std::pair<int, int>> temporal_edges =
      BuildTemporalExposureEdges(model, written, seconds);

  std::vector<double> exif_ev(n, 0.0);
  std::vector<uint8_t> exif_valid(n, 0);
  ParallelFor(n, workers, 1, [&](size_t s) {
    if (const auto ev = ReadJpegExifEv(scene.images[written[s]].source)) {
      exif_ev[s] = *ev;
      exif_valid[s] = 1;
    }
  });
  std::vector<double> valid_exif_vals;
  valid_exif_vals.reserve(n);
  for (size_t s = 0; s < n; ++s)
    if (exif_valid[s])
      valid_exif_vals.push_back(exif_ev[s]);
  const size_t valid_exif_cnt = valid_exif_vals.size();
  const double exif_span =
      valid_exif_cnt >= 2 ? PercentileOf(valid_exif_vals, 0.95) - PercentileOf(valid_exif_vals, 0.05)
                          : 0.0;

  // Verify EXIF independently per lens so a copied/uncalibrated second-lens EXIF never vetoes or
  // corrupts a valid primary lens, and estimate linear-brightness vs EXIF slope per lens.
  std::array<bool, 2> exif_prior_cam{false, false};
  std::array<double, 2> exif_med_cam{0.0, 0.0};
  std::array<double, 2> exif_alpha_cam{1.0, 1.0};
  std::array<size_t, 2> exif_verify_tracks_cam{0, 0};
  std::array<double, 2> exif_raw_p50_cam{0.0, 0.0};
  std::array<double, 2> exif_cor_p50_cam{0.0, 0.0};
  std::vector<double> all_raw_errs, all_exif_errs;
  for (int c = 0; c < 2; ++c) {
    size_t total_c = 0;
    std::vector<double> vals_c;
    for (size_t s = 0; s < n; ++s) {
      if (cam_of_slot[s] != uint8_t(c))
        continue;
      ++total_c;
      if (exif_valid[s])
        vals_c.push_back(exif_ev[s]);
    }
    if (total_c == 0 || vals_c.size() < size_t(std::ceil(kExifMinValidShare * double(total_c))))
      continue;
    const double span_c =
        vals_c.size() >= 2 ? PercentileOf(vals_c, 0.95) - PercentileOf(vals_c, 0.05) : 0.0;
    if (span_c < kExifMinSpanEv)
      continue;
    exif_med_cam[c] = MedianOf(vals_c);

    std::vector<double> pair_slopes;
    struct CamVerifySample {
      std::vector<double> ry;
      std::vector<double> ex;
    };
    std::vector<CamVerifySample> samples_c;
    for (const auto& tr : tracks) {
      if (tr.holdout || tr.obs.size() < 2)
        continue;
      CamVerifySample smp;
      double mn = 1e30, mx = -1e30;
      for (const auto& o : tr.obs) {
        if (o.cam != uint8_t(c) || !exif_valid[o.slot])
          continue;
        const double lr = std::exp2(double(o.log2_rgb[0]));
        const double lg = std::exp2(double(o.log2_rgb[1]));
        const double lb = std::exp2(double(o.log2_rgb[2]));
        const double ry = std::log2(std::max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-6));
        const double ex = exif_ev[o.slot] - exif_med_cam[c];
        smp.ry.push_back(ry);
        smp.ex.push_back(ex);
        mn = std::min(mn, ex);
        mx = std::max(mx, ex);
      }
      if (smp.ry.size() < 2 || mx - mn < kExifVerifyTrackMinSpanEv)
        continue;
      for (size_t a = 0; a < smp.ry.size(); ++a) {
        for (size_t b = a + 1; b < smp.ry.size(); ++b) {
          const double dex = smp.ex[b] - smp.ex[a];
          if (std::abs(dex) >= kExifVerifyTrackMinSpanEv)
            pair_slopes.push_back((smp.ry[b] - smp.ry[a]) / dex);
        }
      }
      samples_c.push_back(std::move(smp));
    }
    if (!pair_slopes.empty()) {
      exif_alpha_cam[c] =
          std::clamp(MedianOf(std::move(pair_slopes)), kExifResponseAlphaMin, kExifResponseAlphaMax);
    }
    exif_verify_tracks_cam[c] = samples_c.size();
    if (samples_c.empty())
      continue;
    std::vector<double> raw_errs_c, exif_errs_c;
    for (const auto& smp : samples_c) {
      std::vector<double> exif_y(smp.ry.size());
      for (size_t k = 0; k < smp.ry.size(); ++k)
        exif_y[k] = smp.ry[k] - exif_alpha_cam[c] * smp.ex[k];
      const double rm = MedianOf(smp.ry), em = MedianOf(exif_y);
      for (size_t k = 0; k < smp.ry.size(); ++k) {
        const double re = std::abs(smp.ry[k] - rm);
        const double ee = std::abs(exif_y[k] - em);
        raw_errs_c.push_back(re);
        exif_errs_c.push_back(ee);
        all_raw_errs.push_back(re);
        all_exif_errs.push_back(ee);
      }
    }
    exif_raw_p50_cam[c] = PercentileOf(raw_errs_c, 0.50);
    exif_cor_p50_cam[c] = PercentileOf(exif_errs_c, 0.50);
    exif_prior_cam[c] = (exif_verify_tracks_cam[c] >= kExifVerifyMinTracks &&
                         exif_cor_p50_cam[c] < kExifPriorMinImproveRatio * exif_raw_p50_cam[c]);
  }

  std::vector<double> exif_prior_rel(n, 0.0);
  std::vector<uint8_t> exif_prior_valid(n, 0);
  for (size_t s = 0; s < n; ++s) {
    const uint8_t c = cam_of_slot[s];
    if (c < 2 && exif_valid[s] && exif_prior_cam[c]) {
      exif_prior_rel[s] = exif_alpha_cam[c] * (exif_ev[s] - exif_med_cam[c]);
      exif_prior_valid[s] = 1;
    }
  }
  const bool exif_prior_active = exif_prior_cam[0] || exif_prior_cam[1];
  const size_t exif_verify_tracks = exif_verify_tracks_cam[0] + exif_verify_tracks_cam[1];
  const double exif_raw_p50 = all_raw_errs.empty() ? 0.0 : PercentileOf(all_raw_errs, 0.50);
  const double exif_cor_p50 = all_exif_errs.empty() ? 0.0 : PercentileOf(all_exif_errs, 0.50);

  // Include temporal edges in solver connectivity so Pass 1/2 match the actual graph.
  std::vector<int> pass_obs_per_img, pass_comp_id, pass_comp_anchors;
  std::vector<std::vector<int>> pass_components;
  size_t pass_largest_idx = 0;
  ComputeExposureComponents(n, tracks, &temporal_edges, pass_obs_per_img, pass_comp_id,
                            pass_components, pass_largest_idx, pass_comp_anchors);
  std::vector<int> active_comp_anchors = FilterComponentAnchorsForExif(
      pass_components, pass_comp_anchors, exif_prior_active, exif_prior_valid);
  cal.report["exif_prior"] = {
      {"valid_images", valid_exif_cnt},
      {"span_p5_p95_ev", exif_span},
      {"verify_tracks", exif_verify_tracks},
      {"raw_p50_ev", exif_raw_p50},
      {"exif_p50_ev", exif_cor_p50},
      {"active", exif_prior_active},
      {"weight", kExifPriorWeight},
      {"per_camera_active", {exif_prior_cam[0], exif_prior_cam[1]}},
      {"per_camera_alpha", {exif_alpha_cam[0], exif_alpha_cam[1]}},
      {"per_camera_verify_tracks", {exif_verify_tracks_cam[0], exif_verify_tracks_cam[1]}},
      {"per_camera_raw_p50_ev", {exif_raw_p50_cam[0], exif_raw_p50_cam[1]}},
      {"per_camera_exif_p50_ev", {exif_cor_p50_cam[0], exif_cor_p50_cam[1]}}};

  std::array<ChannelSolution, 3> ch_sol;
  for (int ch = 0; ch < 3; ++ch) {
    if (!SolveChannelSchur(ch, n, tracks, temporal_edges, active_comp_anchors,
                           pass_components[pass_largest_idx], vig_order, exif_prior_active,
                           exif_prior_rel, exif_prior_valid, kPass1Iters, kPass1HuberEv,
                           ch_sol[ch])) {
      Log("Photometric calibration Pass 1 failed on channel " + std::to_string(ch));
      return cal;
    }
  }

  // Pass 1 outlier trimming across all 3 channels jointly.
  size_t trimmed_obs = 0;
  for (auto& tr : tracks) {
    if (tr.holdout)
      continue;
    for (int ch = 0; ch < 3; ++ch) {
      double sum_y = 0.0;
      int cnt = 0;
      for (const auto& o : tr.obs) {
        if (!o.active)
          continue;
        double v_lg = 0.0;
        if (vig_order[o.cam] > 0) {
          const double r2 = double(o.rho) * double(o.rho);
          v_lg = ch_sol[ch].vig[o.cam][0] * r2 + ch_sol[ch].vig[o.cam][1] * r2 * r2 +
                 (vig_order[o.cam] >= 3 ? ch_sol[ch].vig[o.cam][2] * r2 * r2 * r2 : 0.0);
        }
        sum_y += double(o.log2_rgb[ch]) - ch_sol[ch].e[o.slot] - v_lg;
        ++cnt;
      }
      if (cnt < 2)
        continue;
      const double L_t = sum_y / double(cnt);
      for (auto& o : tr.obs) {
        if (!o.active)
          continue;
        double v_lg = 0.0;
        if (vig_order[o.cam] > 0) {
          const double r2 = double(o.rho) * double(o.rho);
          v_lg = ch_sol[ch].vig[o.cam][0] * r2 + ch_sol[ch].vig[o.cam][1] * r2 * r2 +
                 (vig_order[o.cam] >= 3 ? ch_sol[ch].vig[o.cam][2] * r2 * r2 * r2 : 0.0);
        }
        const double res = std::abs(double(o.log2_rgb[ch]) - ch_sol[ch].e[o.slot] - v_lg - L_t);
        if (res > kOutlierTrimEv) {
          o.active = false;
          ++trimmed_obs;
        }
      }
    }
  }

  std::vector<int> post_obs_per_img, post_comp_id, post_comp_anchors;
  std::vector<std::vector<int>> post_components;
  size_t post_largest_idx = 0;
  ComputeExposureComponents(n, tracks, &temporal_edges, post_obs_per_img, post_comp_id,
                            post_components, post_largest_idx, post_comp_anchors);
  const std::vector<int> post_active_anchors = FilterComponentAnchorsForExif(
      post_components, post_comp_anchors, exif_prior_active, exif_prior_valid);

  auto run_pass2 = [&](const std::array<int, 2>& orders, std::array<ChannelSolution, 3>& out_sol) {
    for (int ch = 0; ch < 3; ++ch) {
      if (!SolveChannelSchur(ch, n, tracks, temporal_edges, post_active_anchors,
                             post_components[post_largest_idx], orders, exif_prior_active,
                             exif_prior_rel, exif_prior_valid, kPass2Iters, kPass2HuberEv,
                             out_sol[ch]))
        return false;
    }
    return true;
  };

  if (!run_pass2(vig_order, ch_sol)) {
    Log("Photometric calibration Pass 2 failed");
    return cal;
  }

  auto build_ev_wb = [&](const std::array<ChannelSolution, 3>& sol,
                         std::vector<double>& out_ev_slot,
                         std::vector<std::array<double, 3>>& out_wb_slot,
                         std::vector<double>& out_rg_slot,
                         std::vector<double>& out_bg_slot) {
    out_ev_slot.assign(n, 0.0);
    std::vector<double> raw_rg(n, 0.0), raw_bg(n, 0.0);
    for (size_t s = 0; s < n; ++s) {
      out_ev_slot[s] =
          0.2126 * sol[0].e[s] + 0.7152 * sol[1].e[s] + 0.0722 * sol[2].e[s];
      raw_rg[s] = sol[0].e[s] - sol[1].e[s];
      raw_bg[s] = sol[2].e[s] - sol[1].e[s];
    }
    const double med_ev = MedianOf(out_ev_slot);
    const double med_rg = MedianOf(raw_rg);
    const double med_bg = MedianOf(raw_bg);
    for (size_t s = 0; s < n; ++s) {
      out_ev_slot[s] -= med_ev;
      raw_rg[s] -= med_rg;
      raw_bg[s] -= med_bg;
    }
    out_rg_slot = SmoothWbChannel(model, written, seconds, raw_rg, train_obs_per_img);
    out_bg_slot = SmoothWbChannel(model, written, seconds, raw_bg, train_obs_per_img);
    out_wb_slot.assign(n, {1.0, 1.0, 1.0});
    for (size_t s = 0; s < n; ++s) {
      const double gr = std::exp2(-out_rg_slot[s]);
      const double gg = 1.0;
      const double gb = std::exp2(-out_bg_slot[s]);
      const double norm = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb;
      out_wb_slot[s] = {gr / norm, gg / norm, gb / norm};
    }
  };

  std::vector<double> ev_slot, rg_slot, bg_slot;
  std::vector<std::array<double, 3>> wb_slot;
  build_ev_wb(ch_sol, ev_slot, wb_slot, rg_slot, bg_slot);

  HoldoutMetrics holdout = EvaluateHoldout(tracks, ch_sol, ev_slot, wb_slot, vig_order);

  // Check physical vignetting bounds and holdout-guided downgrade from order 3 -> 2 if needed.
  std::array<bool, 2> bad_vig{false, false};
  for (int c = 0; c < 2; ++c) {
    for (int ch = 0; ch < 3; ++ch) {
      if (!VignettingInBounds(ch_sol[ch].vig[c], vig_order[c]))
        bad_vig[c] = true;
    }
  }
  if (vig_order[0] == 3 || vig_order[1] == 3) {
    std::array<int, 2> test_order = vig_order;
    bool try_downgrade = false;
    for (int c = 0; c < 2; ++c) {
      if (vig_order[c] == 3 && bad_vig[c]) {
        test_order[c] = 2;
        try_downgrade = true;
      }
    }
    if (!try_downgrade) {
      // Also test order-2 globally on holdout to ensure 6th-order terms actually help or don't hurt.
      test_order = {vig_order[0] == 3 ? 2 : vig_order[0], vig_order[1] == 3 ? 2 : vig_order[1]};
      try_downgrade = (test_order != vig_order);
    }
    if (try_downgrade) {
      std::array<ChannelSolution, 3> sol_o2 = ch_sol;
      if (run_pass2(test_order, sol_o2)) {
        std::vector<double> ev2, rg2, bg2;
        std::vector<std::array<double, 3>> wb2_slot;
        build_ev_wb(sol_o2, ev2, wb2_slot, rg2, bg2);
        const HoldoutMetrics h2 = EvaluateHoldout(tracks, sol_o2, ev2, wb2_slot, test_order);
        const bool any_bad_now = bad_vig[0] || bad_vig[1];
        if (any_bad_now || (h2.lum_samples > 0 &&
                            h2.lum_after_p50 <= holdout.lum_after_p50 + kHoldoutOrderMarginEv)) {
          // Only keep order 3 if it improved holdout by more than margin and stayed in bounds.
          if (any_bad_now || holdout.lum_after_p50 + kHoldoutOrderMarginEv > h2.lum_after_p50) {
            vig_order = test_order;
            ch_sol = std::move(sol_o2);
            ev_slot = std::move(ev2);
            wb_slot = std::move(wb2_slot);
            rg_slot = std::move(rg2);
            bg_slot = std::move(bg2);
            holdout = h2;
          }
        }
      }
    }
  }

  // Bridge any post-trim untied slots from same-lens temporal neighbors rather than keeping unanchored 0-med.
  std::vector<uint8_t> slot_tied(n, 0), slot_valid(n, 0);
  for (size_t s = 0; s < n; ++s) {
    const bool tied =
        (post_comp_id[s] == int(post_largest_idx)) || (exif_prior_valid[s] != 0);
    if (tied) {
      slot_tied[s] = 1;
      slot_valid[s] = 1;
    }
  }
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<size_t> seq;
    for (size_t s = 0; s < n; ++s) {
      if (cam_of_slot[s] == uint8_t(cid))
        seq.push_back(s);
    }
    std::sort(seq.begin(), seq.end(), [&](size_t a, size_t b) {
      const double sa = seconds[written[a]];
      const double sb = seconds[written[b]];
      if (sa != sb)
        return sa < sb;
      return written[a] != written[b] ? written[a] < written[b] : a < b;
    });
    for (size_t i = 0; i < seq.size(); ++i) {
      const size_t s = seq[i];
      if (slot_tied[s])
        continue;
      int left = -1, right = -1;
      for (size_t l = i; l-- > 0;) {
        if (slot_tied[seq[l]]) {
          left = int(seq[l]);
          break;
        }
      }
      for (size_t r = i + 1; r < seq.size(); ++r) {
        if (slot_tied[seq[r]]) {
          right = int(seq[r]);
          break;
        }
      }
      if (left >= 0 && right >= 0) {
        const double tl = seconds[written[size_t(left)]];
        const double tr = seconds[written[size_t(right)]];
        const double ts = seconds[written[s]];
        const double alpha = (tr > tl + 1e-6) ? std::clamp((ts - tl) / (tr - tl), 0.0, 1.0) : 0.5;
        ev_slot[s] = (1.0 - alpha) * ev_slot[size_t(left)] + alpha * ev_slot[size_t(right)];
        slot_valid[s] = 1;
      } else if (left >= 0) {
        ev_slot[s] = ev_slot[size_t(left)];
        slot_valid[s] = 1;
      } else if (right >= 0) {
        ev_slot[s] = ev_slot[size_t(right)];
        slot_valid[s] = 1;
      } else {
        ev_slot[s] = 0.0;
        slot_valid[s] = 0;
      }
    }
  }
  {
    std::vector<double> valid_center;
    valid_center.reserve(n);
    for (size_t s = 0; s < n; ++s) {
      if (slot_valid[s])
        valid_center.push_back(ev_slot[s]);
    }
    const double center_med = MedianOf(std::move(valid_center));
    for (size_t s = 0; s < n; ++s) {
      if (slot_valid[s])
        ev_slot[s] -= center_med;
    }
  }

  for (int c = 0; c < 2; ++c) {
    for (int ch = 0; ch < 3; ++ch) {
      if (!VignettingInBounds(ch_sol[ch].vig[c], vig_order[c])) {
        vig_order[c] = 0;
        for (int k = 0; k < 3; ++k)
          ch_sol[k].vig[c] = {0.0, 0.0, 0.0};
        break;
      }
    }
  }

  for (int c = 0; c < 2; ++c)
    for (int ch = 0; ch < 3; ++ch)
      for (int a = 0; a < vig_order[c]; ++a)
        cal.vig_coeffs_rgb[c][ch][a] = ch_sol[ch].vig[c][a];
  cal.vig_order = vig_order;

  std::vector<double> valid_evs;
  double ev_min = 0.0, ev_max = 0.0;
  double max_abs_rg = 0.0, max_abs_bg = 0.0;
  std::array<std::vector<double>, 2> rg_by_cam, bg_by_cam;
  for (size_t s = 0; s < n; ++s) {
    const uint32_t img_id = written[s];
    if (!slot_valid[s])
      continue;
    cal.exposure_ev[img_id] = ev_slot[s];
    cal.exposure_valid[img_id] = 1;
    cal.wb_gains[img_id] = wb_slot[s];
    valid_evs.push_back(ev_slot[s]);
    if (valid_evs.size() == 1)
      ev_min = ev_max = ev_slot[s];
    else {
      ev_min = std::min(ev_min, ev_slot[s]);
      ev_max = std::max(ev_max, ev_slot[s]);
    }
    max_abs_rg = std::max(max_abs_rg, std::abs(rg_slot[s]));
    max_abs_bg = std::max(max_abs_bg, std::abs(bg_slot[s]));
    const int cam = model.images[img_id].camera;
    rg_by_cam[cam].push_back(rg_slot[s]);
    bg_by_cam[cam].push_back(bg_slot[s]);
  }
  cal.reference_ev = ComputeKdeMode(valid_evs);

  const bool holdout_ok =
      holdout.lum_samples == 0 ||
      (holdout.lum_after_p50 <= kMaxHoldoutMedianEv &&
       (holdout.lum_after_p50 < holdout.lum_before_p50 ||
        (holdout.lum_before_p50 <= 0.02 &&
         holdout.lum_after_p50 <= holdout.lum_before_p50 + 0.005)));
  cal.calibrated = !valid_evs.empty() && holdout_ok;
  cal.wb_calibrated = cal.calibrated;

  Json vig_json = Json::array();
  Json vig_edge_json = Json::array();
  for (int c = 0; c < 2; ++c) {
    Json cam_ch = Json::array();
    Json cam_edge = Json::array();
    for (int ch = 0; ch < 3; ++ch) {
      cam_ch.push_back(
          {cal.vig_coeffs_rgb[c][ch][0], cal.vig_coeffs_rgb[c][ch][1], cal.vig_coeffs_rgb[c][ch][2]});
      cam_edge.push_back(EvaluateVignettingGain(cal.vig_coeffs_rgb[c][ch], vig_order[c], 1.0));
    }
    vig_json.push_back(std::move(cam_ch));
    vig_edge_json.push_back(std::move(cam_edge));
  }
  cal.report["calibrated"] = cal.calibrated;
  cal.report["trimmed_obs"] = trimmed_obs;
  cal.report["vignetting_order"] = {vig_order[0], vig_order[1]};
  cal.report["vignetting_coeffs_rgb"] = std::move(vig_json);
  cal.report["vignetting_edge_gain"] = std::move(vig_edge_json);
  cal.report["exposure"] = {{"calibrated", cal.calibrated},
                            {"valid_images", valid_evs.size()},
                            {"ev_min", ev_min},
                            {"ev_max", ev_max},
                            {"reference_ev", cal.reference_ev}};
  cal.report["white_balance"] = {{"calibrated", cal.wb_calibrated},
                                 {"max_abs_rg_ev", max_abs_rg},
                                 {"max_abs_bg_ev", max_abs_bg},
                                 {"cam_median_rg_ev", {MedianOf(rg_by_cam[0]), MedianOf(rg_by_cam[1])}},
                                 {"cam_median_bg_ev", {MedianOf(bg_by_cam[0]), MedianOf(bg_by_cam[1])}}};
  cal.report["holdout"] = {{"samples", holdout.lum_samples},
                           {"lum_before_p50_ev", holdout.lum_before_p50},
                           {"lum_before_p90_ev", holdout.lum_before_p90},
                           {"lum_after_p50_ev", holdout.lum_after_p50},
                           {"lum_after_p90_ev", holdout.lum_after_p90},
                           {"edge_after_p50_ev", holdout.edge_after_p50},
                           {"cross_lens_rg_p50_ev", holdout.cross_rg_after_p50},
                           {"cross_lens_bg_p50_ev", holdout.cross_bg_after_p50}};
  return cal;
}

void PlanSafeHomogenization(const Reconstruction& model, const std::vector<uint32_t>& written,
                            const std::array<PhotometricCamGrid, 2>& grids,
                            const std::vector<PhotometricViewData>& views,
                            const std::vector<Image>& clip_masks,
                            PhotometricCalibration& cal, std::vector<Image>& post_clip_masks) {
  post_clip_masks.assign(model.images.size(), {});
  if (!cal.calibrated)
    return;

  // Precompute per-camera RGB inverse vignetting maps on the 256 grid.
  std::array<std::array<Image, 3>, 2> inv_vig_maps;
  for (int c = 0; c < 2; ++c) {
    const auto& g = grids[c];
    for (int ch = 0; ch < 3; ++ch) {
      inv_vig_maps[c][ch] = Image::Create(g.width, g.height, 1, PixelType::F32, false);
      for (int y = 0; y < g.height; ++y) {
        float* vp = inv_vig_maps[c][ch].Row<float>(y);
        for (int x = 0; x < g.width; ++x) {
          const float rho = g.rho[size_t(y) * size_t(g.width) + size_t(x)];
          vp[x] = float(
              1.0 / EvaluateVignettingGain(cal.vig_coeffs_rgb[c][ch], cal.vig_order[c], rho));
        }
      }
    }
  }

  size_t homog_cnt = 0, exact_zero_cnt = 0;
  double res_min = 0.0, res_max = 0.0, shift_min = 0.0, shift_max = 0.0;
  bool first = true;
  uint64_t total_static_px = 0, total_new_clip_px = 0, total_dark_sat_px = 0, total_post_mask_px = 0;
  double worst_new_clip_rate = 0.0;
  std::string worst_new_clip_name;

  std::vector<double> lum_vals, max_corr_vals;
  for (const uint32_t id : written) {
    if (!cal.exposure_valid[id])
      continue;
    const uint32_t cid = model.images[id].camera;
    const auto& g = grids[cid];
    const auto& view = views[id];
    const Image& clip = clip_masks[id];
    const bool has_clip = !clip.Empty();
    const auto& wb = cal.wb_gains[id];

    lum_vals.clear();
    max_corr_vals.clear();
    size_t static_unmasked = 0, sat_unmasked = 0;
    for (int y = 0; y < g.height; ++y) {
      const uint8_t* mp = view.static_mask.Row<uint8_t>(y);
      const uint8_t* cp = has_clip ? clip.Row<uint8_t>(y) : nullptr;
      const float* sr = view.lum_srgb.Row<float>(y);
      const float* mr = view.max_srgb.Row<float>(y);
      const float* rp = view.rgb_lin.Row<float>(y);
      const float* iv0 = inv_vig_maps[cid][0].Row<float>(y);
      const float* iv1 = inv_vig_maps[cid][1].Row<float>(y);
      const float* iv2 = inv_vig_maps[cid][2].Row<float>(y);
      for (int x = 0; x < g.width; ++x) {
        if (!mp[x] || (cp && cp[x]))
          continue;
        ++static_unmasked;
        lum_vals.push_back(double(sr[x]));
        if (sr[x] >= 0.94f && mr[x] >= 0.975f) {
          ++sat_unmasked;
        } else {
          const double mx_c = std::max({double(rp[3 * x]) * iv0[x] * wb[0],
                                        double(rp[3 * x + 1]) * iv1[x] * wb[1],
                                        double(rp[3 * x + 2]) * iv2[x] * wb[2]});
          max_corr_vals.push_back(mx_c);
        }
      }
    }

    const double want = cal.exposure_ev[id] - cal.reference_ev;
    double shift = 0.0;
    if (static_unmasked > 0) {
      const double p50 = PercentileOf(lum_vals, 0.50);
      const double p10 = PercentileOf(lum_vals, 0.10);
      if (want < 0.0) {
        const double m98 = max_corr_vals.empty() ? 1.0 : PercentileOf(max_corr_vals, 0.98);
        const double max_brighten =
            m98 < kSafeBrightenTargetLin
                ? std::min(kSafeMaxBrightenEv, std::log2(kSafeBrightenTargetLin / std::max(m98, 1e-4)))
                : 0.0;
        shift = std::max(want, -max_brighten);
      } else if (want > 0.0) {
        const double md50 =
            p50 > kSafeMinP50Srgb
                ? std::log2(std::max<double>(SrgbToLin(float(p50)), 1e-6) /
                            std::max<double>(SrgbToLin(float(kSafeMinP50Srgb)), 1e-6))
                : 0.0;
        const double md10 =
            p10 > kSafeMinP10Srgb
                ? std::log2(std::max<double>(SrgbToLin(float(p10)), 1e-6) /
                            std::max<double>(SrgbToLin(float(kSafeMinP10Srgb)), 1e-6))
                : 0.0;
        const double sat_share = double(sat_unmasked) / double(static_unmasked);
        double sat_cap = kSafeMaxDarkenEv;
        if (sat_share >= kSafeSatHiShare)
          sat_cap = 0.0;
        else if (sat_share > kSafeSatLoShare)
          sat_cap = kSafeMaxDarkenEv * (kSafeSatHiShare - sat_share) /
                    (kSafeSatHiShare - kSafeSatLoShare);
        shift = std::min({want, kSafeMaxDarkenEv, std::max(0.0, md50), std::max(0.0, md10), sat_cap});
      }
    }

    const double residual = want - shift;
    cal.pixel_ev_shift[id] = shift;
    cal.residual_ev[id] = residual;
    ++homog_cnt;
    if (std::abs(residual) < 0.01)
      ++exact_zero_cnt;
    if (first) {
      res_min = res_max = residual;
      shift_min = shift_max = shift;
      first = false;
    } else {
      res_min = std::min(res_min, residual);
      res_max = std::max(res_max, residual);
      shift_min = std::min(shift_min, shift);
      shift_max = std::max(shift_max, shift);
    }

    // Closed-loop post-correction clipping & darkened-saturation audit on the 256 grid.
    const double exp_gain = std::exp2(-shift);
    const float g0 = float(exp_gain * wb[0]);
    const float g1 = float(exp_gain * wb[1]);
    const float g2 = float(exp_gain * wb[2]);
    Image new_clip_raw = Image::Create(g.width, g.height, 1, PixelType::U8, true);
    Image dark_sat_raw = Image::Create(g.width, g.height, 1, PixelType::U8, true);
    uint64_t img_static = 0, img_new_clip = 0;
    for (int y = 0; y < g.height; ++y) {
      const uint8_t* mp = view.static_mask.Row<uint8_t>(y);
      const uint8_t* cp = has_clip ? clip.Row<uint8_t>(y) : nullptr;
      const float* sr = view.lum_srgb.Row<float>(y);
      const float* mr = view.max_srgb.Row<float>(y);
      const float* rp = view.rgb_lin.Row<float>(y);
      const float* iv0 = inv_vig_maps[cid][0].Row<float>(y);
      const float* iv1 = inv_vig_maps[cid][1].Row<float>(y);
      const float* iv2 = inv_vig_maps[cid][2].Row<float>(y);
      uint8_t* ncp = new_clip_raw.Row<uint8_t>(y);
      uint8_t* dsp = dark_sat_raw.Row<uint8_t>(y);
      for (int x = 0; x < g.width; ++x) {
        if (!mp[x])
          continue;
        ++img_static;
        const bool already_clipped = (cp && cp[x] != 0);
        const bool orig_sat = (sr[x] >= 0.94f && mr[x] >= 0.975f);
        if (!orig_sat) {
          const float r_out = rp[3 * x] * iv0[x] * g0;
          const float g_out = rp[3 * x + 1] * iv1[x] * g1;
          const float b_out = rp[3 * x + 2] * iv2[x] * g2;
          const float lum_clamped = 0.2126f * std::min(1.0f, r_out) +
                                    0.7152f * std::min(1.0f, g_out) +
                                    0.0722f * std::min(1.0f, b_out);
          if (lum_clamped >= float(kPostClipLinThresh)) {
            ++img_new_clip;
            if (!already_clipped)
              ncp[x] = 255;
          }
        } else if (shift > kPostDarkSatShiftEv && !already_clipped) {
          ++total_dark_sat_px;
          dsp[x] = 255;
        }
      }
    }
    total_static_px += img_static;
    total_new_clip_px += img_new_clip;
    if (img_static > 0) {
      const double rate = double(img_new_clip) / double(img_static);
      if (rate > worst_new_clip_rate) {
        worst_new_clip_rate = rate;
        worst_new_clip_name = std::to_string(id);
      }
    }
    Image post_mask = std::move(dark_sat_raw);
    if (CountNonZero(new_clip_raw) >= kPostClipMinCompArea) {
      const ConnectedComponents cc = ConnectedComponentsWithStats(new_clip_raw, 8);
      for (size_t idx = 0; idx < cc.labels.size(); ++idx) {
        const int32_t lbl = cc.labels[idx];
        if (lbl > 0 && cc.stats[size_t(lbl)].area >= kPostClipMinCompArea)
          post_mask.bytes[idx] = 255;
      }
    }
    const size_t post_cnt = CountNonZero(post_mask);
    if (post_cnt > 0) {
      total_post_mask_px += uint64_t(post_cnt);
      post_clip_masks[id] = std::move(post_mask);
    }
  }

  cal.report["exposure"]["homogenized_images"] = homog_cnt;
  cal.report["exposure"]["exact_zero_residual_images"] = exact_zero_cnt;
  cal.report["exposure"]["residual_ev_min"] = res_min;
  cal.report["exposure"]["residual_ev_max"] = res_max;
  cal.report["exposure"]["pixel_shift_min"] = shift_min;
  cal.report["exposure"]["pixel_shift_max"] = shift_max;
  cal.report["homogenization"] = {
      {"mode", "safe_bounded"},
      {"new_clip_rate", total_static_px ? double(total_new_clip_px) / double(total_static_px) : 0.0},
      {"worst_frame_new_clip_rate", worst_new_clip_rate},
      {"worst_frame_id", worst_new_clip_name},
      {"darkened_sat_rate", total_static_px ? double(total_dark_sat_px) / double(total_static_px) : 0.0},
      {"post_clip_grid_pixels", total_post_mask_px}};
}

Json PhotometricRules() {
  return {{"photometric_version", 5},
          {"min_srgb", kMinSrgb},
          {"max_srgb", kMaxSrgb},
          {"max_seed_grad", kMaxSeedGrad},
          {"max_track_grad", kMaxTrackGrad},
          {"min_view_cos", kMinViewCos},
          {"las_voxel_size_m", kLasVoxelSizeM},
          {"las_max_project_dist_m", kLasMaxProjectDistM},
          {"las_max_view_angle_cos", kLasMaxViewAngleCos},
          {"max_las_seeds_total", kMaxLasSeedsTotal},
          {"max_sfm_tracks", kMaxSfmTracks},
          {"sfm_max_reproj_px", kSfmMaxReprojPx},
          {"holdout_block_m", kHoldoutBlockM},
          {"vig_min_gain", kVigMinGain},
          {"vig_max_gain", kVigMaxGain},
          {"pass1_huber_ev", kPass1HuberEv},
          {"pass2_huber_ev", kPass2HuberEv},
          {"outlier_trim_ev", kOutlierTrimEv},
          {"exif_prior_weight", kExifPriorWeight},
          {"exif_min_valid_share", kExifMinValidShare},
          {"exif_min_span_ev", kExifMinSpanEv},
          {"exif_verify_track_min_span_ev", kExifVerifyTrackMinSpanEv},
          {"exif_verify_min_tracks", kExifVerifyMinTracks},
          {"exif_prior_min_improve_ratio", kExifPriorMinImproveRatio},
          {"exif_response_alpha_min", kExifResponseAlphaMin},
          {"exif_response_alpha_max", kExifResponseAlphaMax},
          {"exp_smooth_max_dt_s", kExpSmoothMaxDtS},
          {"exp_smooth_weight", kExpSmoothWeight},
          {"exp_smooth_huber_ev", kExpSmoothHuberEv},
          {"exp_global_prior", kExpGlobalPrior},
          {"wb_smooth_max_dt_s", kWbSmoothMaxDtS},
          {"wb_smooth_weight", kWbSmoothWeight},
          {"wb_max_abs_ev", kWbMaxAbsEv},
          {"kde_bandwidth_ev", kKdeBandwidthEv},
          {"safe_max_brighten_ev", kSafeMaxBrightenEv},
          {"safe_brighten_target_lin", kSafeBrightenTargetLin},
          {"safe_max_darken_ev", kSafeMaxDarkenEv},
          {"safe_min_p50_srgb", kSafeMinP50Srgb},
          {"safe_min_p10_srgb", kSafeMinP10Srgb},
          {"safe_sat_lo_share", kSafeSatLoShare},
          {"safe_sat_hi_share", kSafeSatHiShare},
          {"post_clip_lin_thresh", kPostClipLinThresh},
          {"post_dark_sat_shift_ev", kPostDarkSatShiftEv}};
}

namespace {
constexpr char kDiffuseMagic[4] = {'G', 'S', 'D', 'V'};
constexpr uint32_t kDiffuseVersion = 1;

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
  std::vector<float> depth;
  std::vector<uint8_t> weight;
  std::vector<uint8_t> srgb;
};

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
  const float c = std::clamp(lin, 0.0f, 1.0f);
  const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
  return uint8_t(std::clamp(int(std::lround(s * 255.0f)), 0, 255));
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
  if (dist <= 0.25 || dist > 26.0)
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
    if (v.depth.width != grid.width || v.depth.height != grid.height ||
        v.depth.type != PixelType::F32 || v.depth.channels != 1 ||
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
      out.Bytes(v.depth.Row<float>(y), size_t(grid.width) * sizeof(float));
    for (int y = 0; y < grid.height; ++y)
      out.Bytes(v.diffuse_weight.Row<uint8_t>(y), size_t(grid.width));
    for (int y = 0; y < grid.height; ++y)
      out.Bytes(v.srgb_cal.Row<uint8_t>(y), size_t(grid.width) * 3);
  }
  out.Commit();
}

Json RecolorPlyDiffuse(const fs::path& ply_path, const Reconstruction& model,
                       const ShutterMotion* motion, const fs::path& diffuse_views_path,
                       int workers) {
  std::array<LoadedDiffuseGrid, 2> grids{};
  std::vector<LoadedDiffuseView> views;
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
      grids[c].width = in.Value<int32_t>();
      grids[c].height = in.Value<int32_t>();
      grids[c].scale_x = in.Value<double>();
      grids[c].scale_y = in.Value<double>();
    }
    views.resize(num_views);
    for (uint32_t k = 0; k < num_views; ++k) {
      auto& v = views[k];
      v.image_id = in.Value<uint32_t>();
      v.camera_id = in.Value<uint32_t>();
      v.width = in.Value<int32_t>();
      v.height = in.Value<int32_t>();
      if (v.image_id >= model.images.size() || !model.images[v.image_id].registered ||
          v.camera_id >= 2 || v.width != grids[v.camera_id].width ||
          v.height != grids[v.camera_id].height) {
        throw std::runtime_error("Invalid view entry in diffuse_views.bin");
      }
      const size_t n_px = size_t(v.width) * size_t(v.height);
      v.depth.resize(n_px);
      v.weight.resize(n_px);
      v.srgb.resize(n_px * 3);
      in.Bytes(v.depth.data(), n_px * sizeof(float));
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

  constexpr double kCellSizeM = 10.0;
  constexpr double kMaxDistM = 25.0;
  constexpr double kMaxDistSq = kMaxDistM * kMaxDistM;
  constexpr double kMinDirSepCos = 0.965;  // ~15 deg
  constexpr size_t kMaxSelectedViews = 24;
  constexpr size_t kNearestQuota = 8;

  std::unordered_map<ViewCellKey, std::vector<uint32_t>, ViewCellHash> view_grid;
  for (uint32_t k = 0; k < views.size(); ++k) {
    const auto& c = views[k].center;
    const ViewCellKey key{int64_t(std::floor(c.x() / kCellSizeM)),
                          int64_t(std::floor(c.y() / kCellSizeM)),
                          int64_t(std::floor(c.z() / kCellSizeM))};
    view_grid[key].push_back(k);
  }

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

  const auto& srgb_lut = SrgbLut();
  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  std::vector<uint32_t> view_hist(65, 0);

  constexpr uint64_t kChunkVertices = 65536;
  std::vector<uint8_t> chunk_buf;
  std::vector<uint8_t> chunk_recolored;
  std::vector<uint16_t> chunk_valid_views;

  for (uint64_t offset = 0; offset < vertex_count; offset += kChunkVertices) {
    const uint64_t count = std::min(kChunkVertices, vertex_count - offset);
    chunk_buf.resize(size_t(count) * 27);
    chunk_recolored.assign(size_t(count), 0);
    chunk_valid_views.assign(size_t(count), 0);

    ply.seekg(data_offset + std::streamoff(offset * 27ULL));
    ply.read(reinterpret_cast<char*>(chunk_buf.data()), std::streamsize(chunk_buf.size()));
    if (!ply)
      throw std::runtime_error("Failed to read PLY chunk in RecolorPlyDiffuse");

    ParallelFor(size_t(count), workers, 256, [&](size_t idx) {
      float xyz[3]{};
      std::memcpy(xyz, chunk_buf.data() + idx * 27, 12);
      const Eigen::Vector3d X(xyz[0], xyz[1], xyz[2]);

      const int64_t gx = int64_t(std::floor(X.x() / kCellSizeM));
      const int64_t gy = int64_t(std::floor(X.y() / kCellSizeM));
      const int64_t gz = int64_t(std::floor(X.z() / kCellSizeM));

      struct CandView {
        double dist_sq = 0.0;
        uint32_t k = 0;
      };
      std::vector<CandView> cands;
      cands.reserve(64);
      for (int64_t dz = -3; dz <= 3; ++dz) {
        for (int64_t dy = -3; dy <= 3; ++dy) {
          for (int64_t dx = -3; dx <= 3; ++dx) {
            const auto it = view_grid.find({gx + dx, gy + dy, gz + dz});
            if (it == view_grid.end())
              continue;
            for (const uint32_t k : it->second) {
              const Eigen::Vector3d diff = views[k].center - X;
              const double d2 = diff.squaredNorm();
              if (d2 > kMaxDistSq || d2 < 0.0625)
                continue;
              if ((-diff).dot(views[k].fwd) <= 0.1 * std::sqrt(d2))
                continue;
              cands.push_back({d2, k});
            }
          }
        }
      }
      if (cands.size() < 3)
        return;
      std::sort(cands.begin(), cands.end(), [](const CandView& a, const CandView& b) {
        return a.dist_sq != b.dist_sq ? a.dist_sq < b.dist_sq : a.k < b.k;
      });

      std::vector<uint32_t> selected;
      std::vector<Eigen::Vector3d> selected_dirs;
      std::vector<uint8_t> used(cands.size(), 0);
      selected.reserve(kMaxSelectedViews);
      selected_dirs.reserve(kMaxSelectedViews);

      const size_t nearest_limit = std::min(kNearestQuota, cands.size());
      for (size_t i = 0; i < nearest_limit; ++i) {
        selected.push_back(cands[i].k);
        selected_dirs.push_back((views[cands[i].k].center - X).normalized());
        used[i] = 1;
      }
      for (size_t i = nearest_limit; i < cands.size() && selected.size() < kMaxSelectedViews; ++i) {
        const Eigen::Vector3d dir = (views[cands[i].k].center - X).normalized();
        bool diverse = true;
        for (const auto& sd : selected_dirs) {
          if (dir.dot(sd) >= kMinDirSepCos) {
            diverse = false;
            break;
          }
        }
        if (diverse) {
          selected.push_back(cands[i].k);
          selected_dirs.push_back(dir);
          used[i] = 1;
        }
      }
      for (size_t i = nearest_limit; i < cands.size() && selected.size() < kMaxSelectedViews; ++i) {
        if (!used[i])
          selected.push_back(cands[i].k);
      }

      struct ColorObs {
        float lum = 0.0f;
        float r = 0.0f, g = 0.0f, b = 0.0f;
        float w = 0.0f;
        uint32_t k = 0;
      };
      std::vector<ColorObs> obs;
      obs.reserve(selected.size());

      for (const uint32_t k : selected) {
        const auto& v = views[k];
        const auto& grid = grids[v.camera_id];
        double u = 0.0, v_coord = 0.0, d_proj = 0.0, cos_theta = 0.0;
        if (!ProjectPointToDiffuseView(model, motion, grid, v, X, u, v_coord, d_proj, cos_theta))
          continue;
        const int ui = int(std::lround(u));
        const int vi = int(std::lround(v_coord));
        const size_t nidx = size_t(vi) * size_t(v.width) + size_t(ui);
        const float d_j = v.depth[nidx];
        if (d_j <= 0.25f || std::abs(d_proj - double(d_j)) > std::max(0.12, 0.06 * d_proj))
          continue;
        const uint8_t w_u8 = v.weight[nidx];
        if (w_u8 < 64)
          continue;

        const int x0 = int(std::floor(u));
        const int y0 = int(std::floor(v_coord));
        const float fx = float(u - x0), fy = float(v_coord - y0);
        const size_t i00 = (size_t(y0) * size_t(v.width) + size_t(x0)) * 3;
        const size_t i10 = i00 + 3;
        const size_t i01 = i00 + size_t(v.width) * 3;
        const size_t i11 = i01 + 3;
        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w10 = fx * (1.0f - fy);
        const float w01 = (1.0f - fx) * fy;
        const float w11 = fx * fy;

        const float r_lin = w00 * srgb_lut[v.srgb[i00 + 0]] + w10 * srgb_lut[v.srgb[i10 + 0]] +
                            w01 * srgb_lut[v.srgb[i01 + 0]] + w11 * srgb_lut[v.srgb[i11 + 0]];
        const float g_lin = w00 * srgb_lut[v.srgb[i00 + 1]] + w10 * srgb_lut[v.srgb[i10 + 1]] +
                            w01 * srgb_lut[v.srgb[i01 + 1]] + w11 * srgb_lut[v.srgb[i11 + 1]];
        const float b_lin = w00 * srgb_lut[v.srgb[i00 + 2]] + w10 * srgb_lut[v.srgb[i10 + 2]] +
                            w01 * srgb_lut[v.srgb[i01 + 2]] + w11 * srgb_lut[v.srgb[i11 + 2]];
        const float lum = 0.2126f * r_lin + 0.7152f * g_lin + 0.0722f * b_lin;
        const float w_obs =
            (float(w_u8) / 255.0f) * float(cos_theta) / float(std::max(1.0, d_proj * d_proj));
        if (w_obs > 0.0f)
          obs.push_back({lum, r_lin, g_lin, b_lin, w_obs, k});
      }

      if (obs.size() < 3)
        return;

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

      chunk_buf[idx * 27 + 24] = LinToSrgbU8(float(sum_r / sum_w));
      chunk_buf[idx * 27 + 25] = LinToSrgbU8(float(sum_g / sum_w));
      chunk_buf[idx * 27 + 26] = LinToSrgbU8(float(sum_b / sum_w));
      chunk_recolored[idx] = 1;
      chunk_valid_views[idx] = uint16_t(std::min<size_t>(obs.size(), 64));
    });

    for (size_t idx = 0; idx < size_t(count); ++idx) {
      if (chunk_recolored[idx]) {
        ++recolored_points;
        ++view_hist[chunk_valid_views[idx]];
      } else {
        ++fallback_points;
      }
    }

    ply.seekp(data_offset + std::streamoff(offset * 27ULL));
    ply.write(reinterpret_cast<const char*>(chunk_buf.data()), std::streamsize(chunk_buf.size()));
    if (!ply)
      throw std::runtime_error("Failed to write recolored PLY chunk");
  }

  ply.flush();
  ply.close();
  VerifyInitializationPly(ply_path, vertex_count);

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
      "%, median_valid_views=" + std::to_string(median_valid_views) + ")");
  return {{"enabled", true},
          {"total_points", vertex_count},
          {"recolored_points", recolored_points},
          {"fallback_points", fallback_points},
          {"recolored_ratio", ratio},
          {"median_valid_views", median_valid_views}};
}
}  // namespace geosun
