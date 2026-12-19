#include "geometry/photometric_internal.h"
#include "io/cache.h"
#include "io/las.h"
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace geosun {
namespace {
using photometric_internal::ViewCellHash;
using photometric_internal::ViewCellKey;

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
                               double& out_dist, double& out_cos, double* out_px = nullptr,
                               double* out_py = nullptr) {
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
  if (out_px)
    *out_px = px.x();
  if (out_py)
    *out_py = px.y();
  out_dist = dist;
  out_cos = std::max(0.05, cos_theta);
  return true;
}

uint16_t SampleMonoDepthQ(const MonoDepth320Cache& cache, uint32_t image_id, uint32_t camera_id,
                          double px_x, double px_y) {
  if (camera_id >= 2 || image_id >= cache.depth_q.size())
    return 0u;
  const auto& frame = cache.depth_q[image_id];
  if (frame.empty())
    return 0u;
  const auto& mg = cache.grids[camera_id];
  if (mg.width <= 0 || mg.height <= 0 ||
      frame.size() != size_t(mg.width) * size_t(mg.height))
    return 0u;
  const double um = (px_x - double(mg.crop_x)) * mg.scale_x - 0.5;
  const double vm = (px_y - double(mg.crop_y)) * mg.scale_y - 0.5;
  const int mui = int(std::lround(um));
  const int mvi = int(std::lround(vm));
  if (mui < 0 || mui >= mg.width || mvi < 0 || mvi >= mg.height)
    return 0u;
  return frame[size_t(mvi) * size_t(mg.width) + size_t(mui)];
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
  const float d0 = v.depth[idx];
  const float dl = v.depth[il], dr = v.depth[ir], du = v.depth[iu], dd = v.depth[id];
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
                        std::vector<uint32_t>& view_hist,
                        const MonoDepth320Cache* mono_depth_cache = nullptr) {
  constexpr double kMaxDistM = 25.0;
  constexpr double kMaxDistSq = kMaxDistM * kMaxDistM;
  constexpr double kMinDirSepCos = 0.965;  // ~15 deg
  constexpr size_t kMaxSelectedViews = 24;
  constexpr size_t kNearestQuota = 8;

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
    std::vector<uint32_t> selected;
    std::vector<Eigen::Vector3d> selected_dirs;
    std::vector<uint8_t> used;
    std::vector<ColorObs> obs;
    std::vector<ColorObs> side_a;
    std::vector<ColorObs> side_b;
    std::vector<Eigen::Vector3d> winning_normals;
  };

  const auto& srgb_lut = SrgbLut();
  std::vector<uint8_t> recolored(count, 0);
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
            if (d2 > kMaxDistSq || d2 < 0.0625)
              continue;
            if ((-diff).dot(ctx.views[k].fwd) <= 0.1 * std::sqrt(d2))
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

    auto& selected = scratch.selected;
    auto& selected_dirs = scratch.selected_dirs;
    auto& used = scratch.used;
    selected.clear();
    selected_dirs.clear();
    used.assign(cands.size(), 0);

    const size_t nearest_limit = std::min(kNearestQuota, cands.size());
    for (size_t i = 0; i < nearest_limit; ++i) {
      selected.push_back(cands[i].k);
      selected_dirs.push_back((ctx.views[cands[i].k].center - X).normalized());
      used[i] = 1;
    }
    for (size_t i = nearest_limit; i < cands.size() && selected.size() < kMaxSelectedViews; ++i) {
      const Eigen::Vector3d dir = (ctx.views[cands[i].k].center - X).normalized();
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

    auto& obs = scratch.obs;
    obs.clear();
    for (const uint32_t k : selected) {
      const auto& v = ctx.views[k];
      const auto& grid = ctx.grids[v.camera_id];
      double u = 0.0, v_coord = 0.0, d_proj = 0.0, cos_theta = 0.0;
      double px_x = 0.0, px_y = 0.0;
      if (!ProjectPointToDiffuseView(model, motion, grid, v, X, u, v_coord, d_proj, cos_theta,
                                     &px_x, &px_y))
        continue;
      const int ui = int(std::lround(u));
      const int vi = int(std::lround(v_coord));
      const size_t nidx = size_t(vi) * size_t(v.width) + size_t(ui);
      const float d_j = v.depth[nidx];
      bool depth_ok = false;
      double signed_err = 0.0;
      if (d_j > 0.25f) {
        signed_err = d_proj - double(d_j);
        float step_d = 0.0f;
        if (ui > 0 && ui + 1 < v.width && vi > 0 && vi + 1 < v.height) {
          const float dl = v.depth[nidx - 1], dr = v.depth[nidx + 1];
          const float du = v.depth[nidx - size_t(v.width)], dd = v.depth[nidx + size_t(v.width)];
          if (dl > 0.25f && dr > 0.25f && du > 0.25f && dd > 0.25f) {
            const float local_step = std::max(0.5f * std::abs(dr - dl), 0.5f * std::abs(dd - du));
            if (local_step <= 0.12f * d_j + 0.05f)
              step_d = std::min(local_step, 0.04f);
          }
        }
        const double occ_tol = std::max(0.05, 0.03 * d_proj) + 0.5 * double(step_d);
        const double fg_tol = std::max(0.10, 0.05 * d_proj) + 0.5 * double(step_d);
        depth_ok = (signed_err <= occ_tol && -signed_err <= fg_tol);
      }
      if (!depth_ok && mono_depth_cache) {
        const uint16_t mq = SampleMonoDepthQ(*mono_depth_cache, v.image_id, v.camera_id, px_x, px_y);
        if (mq > 0u && mq < MonoDepth320Cache::kDynamicIgnoreSentinel) {
          const double d_mono = double(mq) * double(MonoDepth320Cache::kInvDepthScale);
          if (d_mono > 0.25) {
            const double mono_err = d_proj - d_mono;
            const double mono_tol = std::max(0.10, 0.06 * d_proj);
            if (std::abs(mono_err) <= mono_tol) {
              signed_err = mono_err;
              depth_ok = true;
            }
          }
        }
      }
      if (!depth_ok)
        continue;
      const uint8_t w_u8 = v.weight[nidx];
      if (w_u8 < 64)
        continue;

      const int x0 = int(std::floor(u));
      const int y0 = int(std::floor(v_coord));
      if (x0 < 0 || y0 < 0 || x0 + 1 >= v.width || y0 + 1 >= v.height)
        continue;
      const size_t w00_idx = size_t(y0) * size_t(v.width) + size_t(x0);
      const size_t w10_idx = w00_idx + 1;
      const size_t w01_idx = w00_idx + size_t(v.width);
      const size_t w11_idx = w01_idx + 1;
      if (v.weight[w00_idx] < 64 || v.weight[w10_idx] < 64 || v.weight[w01_idx] < 64 ||
          v.weight[w11_idx] < 64)
        continue;

      const float fx = float(u - x0), fy = float(v_coord - y0);
      const size_t i00 = w00_idx * 3;
      const size_t i10 = w10_idx * 3;
      const size_t i01 = w01_idx * 3;
      const size_t i11 = w11_idx * 3;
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
      if (w_obs > 0.0f) {
        const Eigen::Vector3d dir = (v.center - X).normalized();
        obs.push_back({lum, r_lin, g_lin, b_lin, w_obs, k, ui, vi, dir, signed_err});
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

    if (obs.size() < (split_applied ? 2u : 3u))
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

    verts[idx * 27 + 24] = LinToSrgbU8(float(sum_r / sum_w));
    verts[idx * 27 + 25] = LinToSrgbU8(float(sum_g / sum_w));
    verts[idx * 27 + 26] = LinToSrgbU8(float(sum_b / sum_w));
    recolored[idx] = 1;
    valid_views[idx] = uint16_t(std::min<size_t>(obs.size(), 64));
  });

  for (size_t idx = 0; idx < count; ++idx) {
    if (recolored[idx]) {
      ++recolored_points;
      ++view_hist[valid_views[idx]];
    } else {
      ++fallback_points;
    }
  }
}

Json BuildRecolorSummary(uint64_t vertex_count, uint64_t recolored_points, uint64_t fallback_points,
                         const std::vector<uint32_t>& view_hist) {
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

void WritePlyBufferAtomic(const fs::path& ply_path, const std::vector<uint8_t>& vertices_buf,
                          uint64_t vertex_count) {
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
  PublishFile(pending, ply_path);
}

bool PointInsideRoiBox(const RoiCropBox& box, const Eigen::Vector3d& p) {
  const Eigen::Vector3d center = 0.5 * (box.min + box.max);
  const Eigen::Vector3d half = 0.5 * (box.max - box.min);
  const double cy = std::cos(box.yaw_rad), sy = std::sin(box.yaw_rad);
  const Eigen::Vector3d dp = p - center;
  const double lx = dp.x() * cy + dp.y() * sy;
  const double ly = -dp.x() * sy + dp.y() * cy;
  const double lz = dp.z();
  return std::abs(lx) <= half.x() && std::abs(ly) <= half.y() && std::abs(lz) <= half.z();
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

Json RecolorPlyDiffuseBuffer(std::vector<uint8_t>& vertices_buf, uint64_t vertex_count,
                             const fs::path& ply_path, const Reconstruction& model,
                             const ShutterMotion* motion, const fs::path& diffuse_views_path,
                             int workers) {
  if (vertices_buf.size() != size_t(vertex_count) * 27ULL)
    throw std::runtime_error("Unexpected PLY buffer size in RecolorPlyDiffuseBuffer");
  const DiffuseContext ctx = BuildDiffuseContext(model, diffuse_views_path);
  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  std::vector<uint32_t> view_hist(65, 0);
  if (vertex_count > 0)
    RecolorVertexRange(ctx, model, motion, vertices_buf.data(), size_t(vertex_count), workers,
                       recolored_points, fallback_points, view_hist);

  WritePlyBufferAtomic(ply_path, vertices_buf, vertex_count);
  return BuildRecolorSummary(vertex_count, recolored_points, fallback_points, view_hist);
}

Json CleanMergeAndRecolorPlyBuffer(std::vector<uint8_t>& vertices_buf, uint64_t& vertex_count,
                                   const fs::path& ply_path, const Reconstruction& model,
                                   const ShutterMotion* motion, const fs::path& diffuse_views_path,
                                   const MonoDepth320Cache* mono_depth_cache,
                                   const RoiCropBox* roi_box, int workers) {
  if (vertices_buf.size() != size_t(vertex_count) * 27ULL)
    throw std::runtime_error("Unexpected PLY buffer size in CleanMergeAndRecolorPlyBuffer");
  const DiffuseContext ctx = BuildDiffuseContext(model, diffuse_views_path);

  // 1) Gather reliable visual SfM points (reproj_err <= 2.5 px, track >= 2, within ROI or 50 m)
  // and index them in a 0.32 m spatial hash so duplicate (< 6 cm) and drifted LAS shell
  // (6..30 cm along ray, < 8 cm lateral) checks run in O(1) 3x3x3 lookups.
  struct SfmEntry {
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    Eigen::Vector3d view_dir = Eigen::Vector3d::Zero();  // unit ray from camera -> SfM point
    std::array<uint8_t, 3> rgb{128, 128, 128};
  };
  constexpr double kSfmCellM = 0.32;
  const bool has_roi = roi_box && roi_box->valid;
  std::vector<SfmEntry> sfm_points;
  sfm_points.reserve(model.points.size());
  std::unordered_map<ViewCellKey, std::vector<uint32_t>, ViewCellHash> sfm_grid;
  sfm_grid.reserve(model.points.size() / 2 + 16);

  for (const auto& pt : model.points) {
    if (pt.track.size() < 2 || !std::isfinite(pt.error) || pt.error > 2.5 || !pt.xyz.allFinite())
      continue;
    if (has_roi && !PointInsideRoiBox(*roi_box, pt.xyz))
      continue;
    Eigen::Vector3d ray_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d nearest_ray = Eigen::Vector3d::Zero();
    double min_d2 = std::numeric_limits<double>::infinity();
    size_t valid_obs = 0;
    for (const auto& obs : pt.track) {
      if (obs.image >= model.images.size() || !model.images[obs.image].registered)
        continue;
      const Eigen::Vector3d v = pt.xyz - model.images[obs.image].pose.Center();
      const double d2 = v.squaredNorm();
      if (!(d2 > 1e-6) || !std::isfinite(d2))
        continue;
      const Eigen::Vector3d dir = v / std::sqrt(d2);
      ray_sum += dir;
      if (d2 < min_d2) {
        min_d2 = d2;
        nearest_ray = dir;
      }
      ++valid_obs;
    }
    if (valid_obs < 2)
      continue;
    if (!has_roi && min_d2 > 50.0 * 50.0)
      continue;
    Eigen::Vector3d view_dir =
        (ray_sum.squaredNorm() > 0.04) ? ray_sum.normalized() : nearest_ray;
    const uint32_t sfm_idx = uint32_t(sfm_points.size());
    sfm_points.push_back({pt.xyz, view_dir, pt.color});
    const ViewCellKey key{int64_t(std::floor(pt.xyz.x() / kSfmCellM)),
                          int64_t(std::floor(pt.xyz.y() / kSfmCellM)),
                          int64_t(std::floor(pt.xyz.z() / kSfmCellM))};
    sfm_grid[key].push_back(sfm_idx);
  }

  // 2) Parallel Rule 1 (multi-view MoGe-2 free-space & dynamic-mask carving) + Rule 2 (visual SfM
  // duplicate & drifted-shell suppression) over all input LAS vertices.
  enum LasStatus : uint8_t {
    kKeep = 0,
    kCarveFreeSpace = 1,
    kCarveDynamic = 2,
    kSuppressNearSfm = 3,
  };
  const uint64_t input_las_points = vertex_count;
  std::vector<uint8_t> status(size_t(input_las_points), kKeep);

  const bool do_carve = mono_depth_cache != nullptr && !mono_depth_cache->depth_q.empty();
  const bool do_sfm_dedup = !sfm_points.empty();
  if (input_las_points > 0 && (do_carve || do_sfm_dedup)) {
    constexpr double kMaxDistM = 25.0;
    constexpr double kMaxDistSq = kMaxDistM * kMaxDistM;
    constexpr double kMinDirSepCos = 0.965;  // ~15 deg
    constexpr size_t kMaxSelectedViews = 24;
    constexpr size_t kNearestQuota = 8;

    struct CandView {
      double dist_sq = 0.0;
      uint32_t k = 0;
    };
    struct CarveScratch {
      std::vector<CandView> cands;
      std::vector<uint32_t> selected;
      std::vector<Eigen::Vector3d> selected_dirs;
      std::vector<uint8_t> used;
    };

    const uint8_t* raw_verts = vertices_buf.data();
    ParallelFor(size_t(input_las_points), workers, 256, [&](size_t idx) {
      thread_local CarveScratch scratch;
      float xyz[3]{};
      std::memcpy(xyz, raw_verts + idx * 27, 12);
      const Eigen::Vector3d X(xyz[0], xyz[1], xyz[2]);

      if (do_carve) {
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
                if (d2 > kMaxDistSq || d2 < 0.0625)
                  continue;
                if ((-diff).dot(ctx.views[k].fwd) <= 0.1 * std::sqrt(d2))
                  continue;
                cands.push_back({d2, k});
              }
            }
          }
        }
        if (cands.size() >= 2) {
          std::sort(cands.begin(), cands.end(), [](const CandView& a, const CandView& b) {
            return a.dist_sq != b.dist_sq ? a.dist_sq < b.dist_sq : a.k < b.k;
          });
          auto& selected = scratch.selected;
          auto& selected_dirs = scratch.selected_dirs;
          auto& used = scratch.used;
          selected.clear();
          selected_dirs.clear();
          used.assign(cands.size(), 0);

          const size_t nearest_limit = std::min(kNearestQuota, cands.size());
          for (size_t i = 0; i < nearest_limit; ++i) {
            selected.push_back(cands[i].k);
            selected_dirs.push_back((ctx.views[cands[i].k].center - X).normalized());
            used[i] = 1;
          }
          for (size_t i = nearest_limit; i < cands.size() && selected.size() < kMaxSelectedViews;
               ++i) {
            const Eigen::Vector3d dir = (ctx.views[cands[i].k].center - X).normalized();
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
          for (size_t i = nearest_limit; i < cands.size() && selected.size() < kMaxSelectedViews;
               ++i) {
            if (!used[i])
              selected.push_back(cands[i].k);
          }

          int n_carve = 0, n_support = 0, n_ignore = 0;
          for (const uint32_t k : selected) {
            const auto& v = ctx.views[k];
            const auto& grid = ctx.grids[v.camera_id];
            double u = 0.0, v_coord = 0.0, d_proj = 0.0, cos_theta = 0.0;
            double px_x = 0.0, px_y = 0.0;
            if (!ProjectPointToDiffuseView(model, motion, grid, v, X, u, v_coord, d_proj, cos_theta,
                                           &px_x, &px_y))
              continue;
            const int ui = int(std::lround(u));
            const int vi = int(std::lround(v_coord));
            const size_t nidx = size_t(vi) * size_t(v.width) + size_t(ui);
            const uint8_t w_u8 = v.weight[nidx];
            const uint16_t mq =
                SampleMonoDepthQ(*mono_depth_cache, v.image_id, v.camera_id, px_x, px_y);
            if (mq == MonoDepth320Cache::kDynamicIgnoreSentinel) {
              ++n_ignore;
            } else if (mq > 0u && w_u8 >= 64) {
              const double d_mono = double(mq) * double(MonoDepth320Cache::kInvDepthScale);
              if (d_mono > 0.1) {
                const double tol = std::max(0.15, 0.08 * d_mono);
                if (d_proj < d_mono - tol)
                  ++n_carve;
                else if (std::abs(d_proj - d_mono) <= tol)
                  ++n_support;
              }
            }
          }
          if (n_carve >= 3 && n_carve >= 2 * n_support) {
            status[idx] = kCarveFreeSpace;
            return;
          }
          if (n_support == 0 && n_ignore >= 2) {
            status[idx] = kCarveDynamic;
            return;
          }
        }
      }

      if (do_sfm_dedup) {
        const int64_t sx = int64_t(std::floor(X.x() / kSfmCellM));
        const int64_t sy = int64_t(std::floor(X.y() / kSfmCellM));
        const int64_t sz = int64_t(std::floor(X.z() / kSfmCellM));
        bool suppressed = false;
        for (int64_t dz = -1; dz <= 1 && !suppressed; ++dz) {
          for (int64_t dy = -1; dy <= 1 && !suppressed; ++dy) {
            for (int64_t dx = -1; dx <= 1 && !suppressed; ++dx) {
              const auto it = sfm_grid.find({sx + dx, sy + dy, sz + dz});
              if (it == sfm_grid.end())
                continue;
              for (const uint32_t si : it->second) {
                const auto& sfm = sfm_points[si];
                const Eigen::Vector3d delta = X - sfm.xyz;
                const double d2 = delta.squaredNorm();
                if (d2 < 0.06 * 0.06) {
                  suppressed = true;
                  break;
                }
                if (d2 <= 0.315 * 0.315) {
                  const double along = delta.dot(sfm.view_dir);
                  if (std::abs(along) <= 0.30) {
                    const double lat2 = d2 - along * along;
                    if (lat2 < 0.08 * 0.08) {
                      suppressed = true;
                      break;
                    }
                  }
                }
              }
            }
          }
        }
        if (suppressed)
          status[idx] = kSuppressNearSfm;
      }
    });
  }

  // 3) Compact kept LAS points and append visual SfM points into vertices_buf.
  uint64_t carved_freespace = 0;
  uint64_t carved_dynamic = 0;
  uint64_t suppressed_near_sfm = 0;
  uint64_t kept_las = 0;
  for (size_t i = 0; i < size_t(input_las_points); ++i) {
    switch (status[i]) {
      case kKeep:
        if (kept_las != i)
          std::memcpy(vertices_buf.data() + kept_las * 27ULL, vertices_buf.data() + i * 27ULL, 27);
        ++kept_las;
        break;
      case kCarveFreeSpace:
        ++carved_freespace;
        break;
      case kCarveDynamic:
        ++carved_dynamic;
        break;
      case kSuppressNearSfm:
        ++suppressed_near_sfm;
        break;
      default:
        break;
    }
  }

  const uint64_t merged_sfm = uint64_t(sfm_points.size());
  const uint64_t final_points = kept_las + merged_sfm;
  vertices_buf.resize(size_t(final_points) * 27ULL);
  for (size_t i = 0; i < sfm_points.size(); ++i) {
    uint8_t* dst = vertices_buf.data() + (kept_las + uint64_t(i)) * 27ULL;
    const float coords[6] = {float(sfm_points[i].xyz.x()), float(sfm_points[i].xyz.y()),
                             float(sfm_points[i].xyz.z()), 0.0f, 0.0f, 0.0f};
    std::memcpy(dst, coords, 24);
    dst[24] = sfm_points[i].rgb[0];
    dst[25] = sfm_points[i].rgb[1];
    dst[26] = sfm_points[i].rgb[2];
  }
  vertex_count = final_points;

  // 4) Unified calibrated diffuse recoloring across all kept LAS + merged SfM points.
  uint64_t recolored_points = 0;
  uint64_t fallback_points = 0;
  std::vector<uint32_t> view_hist(65, 0);
  if (final_points > 0)
    RecolorVertexRange(ctx, model, motion, vertices_buf.data(), size_t(final_points), workers,
                       recolored_points, fallback_points, view_hist, mono_depth_cache);

  WritePlyBufferAtomic(ply_path, vertices_buf, final_points);
  Log("LAS PLY cleaning: input=" + std::to_string(input_las_points) +
      ", carved_freespace=" + std::to_string(carved_freespace) +
      ", carved_dynamic=" + std::to_string(carved_dynamic) +
      ", suppressed_near_sfm=" + std::to_string(suppressed_near_sfm) +
      ", kept_las=" + std::to_string(kept_las) +
      ", merged_sfm=" + std::to_string(merged_sfm) +
      ", final=" + std::to_string(final_points));
  return {{"diffuse_recoloring",
           BuildRecolorSummary(final_points, recolored_points, fallback_points, view_hist)},
          {"las_visibility_cleaning",
           {{"enabled", true},
            {"input_las_points", input_las_points},
            {"carved_freespace", carved_freespace},
            {"carved_dynamic", carved_dynamic},
            {"suppressed_near_sfm", suppressed_near_sfm},
            {"kept_las_points", kept_las},
            {"merged_sfm_points", merged_sfm},
            {"final_points", final_points}}}};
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
                       recolored_points, fallback_points, view_hist);

    ply.seekp(data_offset + std::streamoff(offset * 27ULL));
    ply.write(reinterpret_cast<const char*>(chunk_buf.data()), std::streamsize(chunk_buf.size()));
    if (!ply)
      throw std::runtime_error("Failed to write recolored PLY chunk");
  }

  ply.flush();
  ply.close();
  VerifyInitializationPly(ply_path, vertex_count);
  return BuildRecolorSummary(vertex_count, recolored_points, fallback_points, view_hist);
}
}  // namespace geosun
