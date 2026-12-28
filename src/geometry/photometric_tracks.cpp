#include "geometry/photometric_internal.h"
#include <unordered_map>

namespace geosun::photometric_internal {
namespace {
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
}  // namespace

std::vector<PhotometricTrack> BuildPhotometricTracks(
    const Reconstruction& model, const ShutterMotion* motion, const std::vector<uint32_t>& written,
    const std::vector<int>& slot_of_image, const std::vector<Eigen::Matrix3d>& rotations,
    const std::vector<Eigen::Vector3d>& translations, const std::vector<Eigen::Vector3d>& centers,
    const std::array<PhotometricCamGrid, 2>& grids, const std::vector<PhotometricViewData>& views,
    int workers, size_t& out_las_tracks, size_t& out_sfm_tracks) {
  const float lin_min = SrgbToLin(float(kMinSrgb));
  const float lin_max = SrgbToLin(float(kMaxSrgb));
  const auto& lin_lut = SrgbU16ToLinLut();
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

    constexpr uint8_t kSeedMask = kPhotoFlagStatic | kPhotoFlagDepthSmooth | kPhotoFlagLowSeedGrad;
    std::array<std::vector<LasSeed>, 3> bands;
    for (int y = 1; y < grid.height - 1; ++y) {
      const uint8_t* fp = view.flags.Row<uint8_t>(y);
      const uint16_t* rp = view.rgb_srgb_u16.Row<uint16_t>(y);
      const uint16_t* dp = view.depth_mm.Row<uint16_t>(y);
      const uint16_t* d_prev = view.depth_mm.Row<uint16_t>(y - 1);
      const uint16_t* d_next = view.depth_mm.Row<uint16_t>(y + 1);
      for (int x = 1; x < grid.width - 1; ++x) {
        if ((fp[x] & kSeedMask) != kSeedMask)
          continue;
        const size_t gidx = size_t(y) * size_t(grid.width) + size_t(x);
        const float rho = grid.rho[gidx];
        if (rho <= 0.f || rho >= float(kMaxProjRho))
          continue;
        const uint16_t* c16 = rp + 3 * x;
        const float c0 = lin_lut[c16[0]], c1 = lin_lut[c16[1]], c2 = lin_lut[c16[2]];
        if (std::min({c0, c1, c2}) <= lin_min || std::max({c0, c1, c2}) >= lin_max)
          continue;
        const float d0 = PhotoDepthMeters(dp[x]), dl = PhotoDepthMeters(dp[x - 1]),
                    dr = PhotoDepthMeters(dp[x + 1]), du = PhotoDepthMeters(d_prev[x]),
                    dd = PhotoDepthMeters(d_next[x]);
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
      double cos_inc = 1.0;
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
            const double cos_inc = (to_cam / dist).dot(seed.normal);
            if (cos_inc < kLasMaxViewAngleCos)
              continue;
            cands.push_back({dist, cos_inc, slot_j});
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
      constexpr uint8_t kTrackMask = kPhotoFlagStatic | kPhotoFlagLowTrackGrad;
      if ((view_j.flags.At<uint8_t>(vi, ui) & kTrackMask) != kTrackMask)
        continue;
      const float d_j = PhotoDepthMeters(view_j.depth_mm.At<uint16_t>(vi, ui));
      if (d_j <= 0.30f || std::abs(d_proj - double(d_j)) > std::max(0.08, 0.05 * d_proj))
        continue;
      const auto c_lin = SampleBilinearRgbLin(view_j.rgb_srgb_u16, u, v);
      if (std::min({c_lin[0], c_lin[1], c_lin[2]}) <= lin_min ||
          std::max({c_lin[0], c_lin[1], c_lin[2]}) >= lin_max)
        continue;
      const float log2_eff_dist =
          float(std::log2(d_proj) - 0.5 * std::log2(std::clamp(cf.cos_inc, kLasMaxViewAngleCos, 1.0)));
      valid_obs.push_back(
          {cf.slot, cam_j, rho_j, log2_eff_dist,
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
        constexpr uint8_t kTrackMask = kPhotoFlagStatic | kPhotoFlagLowTrackGrad;
        if ((view.flags.At<uint8_t>(vi, ui) & kTrackMask) != kTrackMask)
          continue;
        const float rho = grid.rho[size_t(vi) * size_t(grid.width) + size_t(ui)];
        if (rho <= 0.f || rho >= float(kMaxProjRho))
          continue;
        const double dist = (pt.xyz - centers[o.image]).norm();
        if (!(dist > 0.25) || !std::isfinite(dist))
          continue;
        const auto c_lin = SampleBilinearRgbLin(view.rgb_srgb_u16, u, v);
        if (std::min({c_lin[0], c_lin[1], c_lin[2]}) <= lin_min ||
            std::max({c_lin[0], c_lin[1], c_lin[2]}) >= lin_max)
          continue;
        tr.obs.push_back(
            {uint32_t(slot), cid, rho, float(std::log2(dist)),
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

}  // namespace geosun::photometric_internal
