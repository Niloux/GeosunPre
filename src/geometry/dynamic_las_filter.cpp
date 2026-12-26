#include "geometry/dynamic_las_filter.h"
#include "core/image_ops.h"
#include "geometry/supervision.h"
#include "gpu/supervision_kernels.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <thread>

namespace geosun {
namespace {
constexpr double kAdjustedGpsEpochShift = 1e9;
constexpr double kMinClockOverlapFraction = 0.10;
constexpr double kClockSpanPaddingSec = 1.0;

std::pair<int, int> GridSizeForCamera(const Camera& cam, int max_size) {
  const int longest = std::max(cam.width, cam.height);
  if (longest <= 0 || longest <= max_size)
    return {std::max(1, cam.width), std::max(1, cam.height)};
  const double scale = double(max_size) / double(longest);
  return {std::max(1, int(std::lround(double(cam.width) * scale))),
          std::max(1, int(std::lround(double(cam.height) * scale)))};
}

bool ProjectFisheye(const Eigen::Vector3d& xc, double fx, double fy, double cx, double cy,
                    double k1, double k2, double k3, double k4, double& u, double& v) noexcept {
  if (!(xc.z() > 0.05))
    return false;
  const double r = std::hypot(xc.x(), xc.y());
  const double theta = std::atan2(r, xc.z());
  if (theta > supervision_gpu::MaxTheta)
    return false;
  const double t2 = theta * theta;
  const double radial = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
  const double s = r > 1e-12 ? (radial / r) : 1.0;
  u = fx * xc.x() * s + cx;
  v = fy * xc.y() * s + cy;
  return std::isfinite(u) && std::isfinite(v);
}
}  // namespace

Json DynamicLasFilterStats::ToJson() const {
  return {{"version", DynamicLasFilter::kVersion},
          {"enabled", enabled},
          {"synced_gps_time", synced_gps_time},
          {"clock_mode", clock_mode},
          {"near_camera_radius_m", DynamicLasFilter::kNearCameraRadiusM},
          {"sync_window_s", DynamicLasFilter::kSyncWindowSec},
          {"culled_near_camera", culled_near_camera},
          {"culled_sync_mask", culled_sync_mask},
          {"total_tested", total_tested},
          {"total_kept", total_tested - culled_near_camera - culled_sync_mask}};
}

DynamicLasFilter::DynamicLasFilter(const Scene& scene, const Reconstruction& uncropped_model,
                                   const fs::path& masks_dir, double time_offset_s) {
  stats_.enabled = true;
  const size_t n_cams = std::min<size_t>(2, uncropped_model.cameras.size());
  std::array<Image, 2> rig_down;
  for (size_t c = 0; c < n_cams; ++c) {
    const auto& cam = uncropped_model.cameras[c];
    const auto [gw, gh] = GridSizeForCamera(cam, kMaskMaxSize);
    cams_[c].fx = cam.params[0];
    cams_[c].fy = cam.params[1];
    cams_[c].cx = cam.params[2];
    cams_[c].cy = cam.params[3];
    cams_[c].k1 = cam.params[4];
    cams_[c].k2 = cam.params[5];
    cams_[c].k3 = cam.params[6];
    cams_[c].k4 = cam.params[7];
    cams_[c].full_w = cam.width;
    cams_[c].full_h = cam.height;
    cams_[c].grid_w = gw;
    cams_[c].grid_h = gh;
    cams_[c].sx = cam.width > 0 ? double(gw) / double(cam.width) : 1.0;
    cams_[c].sy = cam.height > 0 ? double(gh) / double(cam.height) : 1.0;

    const fs::path rig_path = masks_dir / ("rig_mask_" + std::to_string(c) + ".png");
    if (fs::is_regular_file(rig_path)) {
      const Image rig_full = ReadImage(rig_path, ImageReadMode::Gray);
      if (!rig_full.Empty())
        rig_down[c] = DownsampleMaskAnyOr(rig_full, gw, gh);
    }
  }

  std::vector<uint32_t> reg_ids;
  reg_ids.reserve(scene.images.size());
  for (const auto& exp : scene.images) {
    if (exp.id < scene.images.size() && exp.id < uncropped_model.images.size() &&
        uncropped_model.images[exp.id].registered && uncropped_model.images[exp.id].camera < n_cams)
      reg_ids.push_back(exp.id);
  }
  if (reg_ids.empty())
    return;

  // Read and downsample finalized static masks in parallel.
  std::vector<Image> down_masks(reg_ids.size());
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  ParallelFor(reg_ids.size(), workers, 4, [&](size_t i) {
    const uint32_t id = reg_ids[i];
    const uint32_t c = uncropped_model.images[id].camera;
    const fs::path mpath = masks_dir / (std::to_string(id) + ".png");
    if (!fs::is_regular_file(mpath))
      return;
    const Image raw = ReadImage(mpath, ImageReadMode::Gray);
    if (raw.Empty())
      return;
    down_masks[i] = Resize(raw, cams_[c].grid_w, cams_[c].grid_h, ResizeMode::Nearest);
  });

  // Valid domain per lens = geometric 160-deg fisheye domain excluding fixed rig_down, so
  // persistently operator-occluded regions (mask==0 on every frame) remain observable and get
  // filtered instead of turning into unobservable blind spots.
  std::array<std::vector<uint8_t>, 2> domain;
  for (size_t c = 0; c < n_cams; ++c) {
    const size_t n_px = size_t(cams_[c].grid_w) * size_t(cams_[c].grid_h);
    domain[c].assign(n_px, 0);
    const auto& cam = uncropped_model.cameras[c];
    if (cam.width > 0 && cam.height > 0 && cam.params[0] > 0.0 && cam.params[1] > 0.0) {
      Camera grid_cam = cam;
      grid_cam.width = cams_[c].grid_w;
      grid_cam.height = cams_[c].grid_h;
      grid_cam.params[0] *= cams_[c].sx;
      grid_cam.params[1] *= cams_[c].sy;
      grid_cam.params[2] *= cams_[c].sx;
      grid_cam.params[3] *= cams_[c].sy;
      const Image geom_mask = grid_cam.Mask(FieldOfViewDegrees);
      for (size_t k = 0; k < n_px && k < geom_mask.bytes.size(); ++k)
        if (geom_mask.bytes[k] > 0)
          domain[c][k] = 1;
    }
  }
  for (size_t c = 0; c < n_cams; ++c) {
    if (!rig_down[c].Empty()) {
      auto& dom = domain[c];
      for (size_t k = 0; k < dom.size(); ++k)
        if (rig_down[c].bytes[k] > 0)
          dom[k] = 0;
    }
  }

  frames_.reserve(reg_ids.size());
  for (size_t i = 0; i < reg_ids.size(); ++i) {
    const uint32_t id = reg_ids[i];
    const auto& exp = scene.images[id];
    const auto& img = uncropped_model.images[id];
    const uint32_t c = img.camera;
    const Eigen::Vector3d center = img.pose.Center();

    FrameEntry fe;
    fe.image_id = id;
    fe.camera = c;
    fe.week_sec = exp.seconds + time_offset_s;
    fe.full_gps = ExposureTime(exp) + time_offset_s;
    fe.sort_time = fe.week_sec;
    fe.rotation = img.pose.Rotation().toRotationMatrix();
    fe.translation = img.pose.Translation();
    fe.center = center;
    if (!down_masks[i].Empty()) {
      fe.width = cams_[c].grid_w;
      fe.height = cams_[c].grid_h;
      const size_t n_px = down_masks[i].bytes.size();
      fe.tri_mask.resize(n_px);
      const auto& dom = domain[c];
      const auto& mb = down_masks[i].bytes;
      for (size_t k = 0; k < n_px; ++k) {
        if (!dom[k])
          fe.tri_mask[k] = 2;
        else
          fe.tri_mask[k] = (mb[k] == 0) ? 1 : 0;
      }
    }
    frames_.push_back(std::move(fe));
  }
}

void DynamicLasFilter::DetectClockMode(const LasHeader& header,
                                       const std::vector<LasPoint>& chunk) {
  if (frames_.empty() || (header.format != 1 && header.format != 3 && header.format < 6)) {
    clock_checked_ = true;
    stats_.synced_gps_time = false;
    stats_.clock_mode = "none";
    return;
  }

  struct ModeRange {
    const char* name;
    double lo;
    double hi;
    size_t hits;
  };
  double w_lo = std::numeric_limits<double>::infinity(),
         w_hi = -std::numeric_limits<double>::infinity();
  double f_lo = std::numeric_limits<double>::infinity(),
         f_hi = -std::numeric_limits<double>::infinity();
  for (const auto& fe : frames_) {
    w_lo = std::min(w_lo, fe.week_sec);
    w_hi = std::max(w_hi, fe.week_sec);
    f_lo = std::min(f_lo, fe.full_gps);
    f_hi = std::max(f_hi, fe.full_gps);
  }
  std::array<ModeRange, 3> modes{{
      {"week_seconds", w_lo - kClockSpanPaddingSec, w_hi + kClockSpanPaddingSec, 0},
      {"adjusted_gps", f_lo - kAdjustedGpsEpochShift - kClockSpanPaddingSec,
       f_hi - kAdjustedGpsEpochShift + kClockSpanPaddingSec, 0},
      {"full_gps", f_lo - kClockSpanPaddingSec, f_hi + kClockSpanPaddingSec, 0},
  }};

  const size_t max_samples = std::min<size_t>(chunk.size(), 4096);
  const size_t stride = std::max<size_t>(1, chunk.size() / std::max<size_t>(1, max_samples));
  size_t finite_count = 0;
  for (size_t i = 0; i < chunk.size(); i += stride) {
    const double t = chunk[i].gps_time;
    if (!std::isfinite(t))
      continue;
    ++finite_count;
    for (auto& m : modes)
      if (t >= m.lo && t <= m.hi)
        ++m.hits;
  }
  if (finite_count == 0)
    return;

  size_t best_idx = 0;
  for (size_t k = 1; k < modes.size(); ++k)
    if (modes[k].hits > modes[best_idx].hits)
      best_idx = k;
  size_t second_hits = 0;
  for (size_t k = 0; k < modes.size(); ++k)
    if (k != best_idx)
      second_hits = std::max(second_hits, modes[k].hits);
  const double overlap = double(modes[best_idx].hits) / double(finite_count);
  const bool unique_sparse_hit = (modes[best_idx].hits >= 64 && second_hits == 0);
  if (overlap < kMinClockOverlapFraction && !unique_sparse_hit) {
    // Do not latch failure on lead-in chunks before exposures begin; keep probing later chunks
    // cheaply while skipping both sync-mask and near-camera culling on this non-overlapping chunk.
    stats_.synced_gps_time = false;
    stats_.clock_mode = "unsynced";
    return;
  }

  clock_checked_ = true;
  stats_.synced_gps_time = true;
  stats_.clock_mode = modes[best_idx].name;
  for (auto& fe : frames_) {
    if (best_idx == 0)
      fe.sort_time = fe.week_sec;
    else if (best_idx == 1)
      fe.sort_time = fe.full_gps - kAdjustedGpsEpochShift;
    else
      fe.sort_time = fe.full_gps;
  }
  std::sort(frames_.begin(), frames_.end(), [](const FrameEntry& a, const FrameEntry& b) {
    if (a.sort_time != b.sort_time)
      return a.sort_time < b.sort_time;
    return a.image_id < b.image_id;
  });
  frame_times_.resize(frames_.size());
  for (size_t i = 0; i < frames_.size(); ++i)
    frame_times_[i] = frames_[i].sort_time;
}

void DynamicLasFilter::FilterChunk(const LasHeader& header, const std::vector<LasPoint>& chunk,
                                   std::vector<uint8_t>& out_drop, int workers) {
  out_drop.assign(chunk.size(), 0);
  if (chunk.empty())
    return;
  if (!clock_checked_)
    DetectClockMode(header, chunk);

  stats_.total_tested += uint64_t(chunk.size());
  if (!stats_.synced_gps_time || frames_.empty())
    return;

  const int n_workers =
      workers > 0 ? workers : std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  constexpr double kNearR2 = kNearCameraRadiusM * kNearCameraRadiusM;
  std::atomic<uint64_t> near_culled{0};
  std::atomic<uint64_t> sync_culled{0};

  ParallelFor(chunk.size(), n_workers, 4096, [&](size_t i) {
    const auto& pt = chunk[i];
    const double tp = pt.gps_time;
    if (!std::isfinite(tp))
      return;
    const auto lo_it = std::lower_bound(frame_times_.begin(), frame_times_.end(), tp - kSyncWindowSec);
    if (lo_it == frame_times_.end() || *lo_it > tp + kSyncWindowSec)
      return;
    const size_t lo = size_t(lo_it - frame_times_.begin());
    const Eigen::Vector3d world = LasCoordinates(header, pt);

    size_t hi = lo;
    while (hi < frames_.size() && frame_times_[hi] <= tp + kSyncWindowSec) {
      if ((world - frames_[hi].center).squaredNorm() < kNearR2) {
        out_drop[i] = 1;
        near_culled.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      ++hi;
    }

    size_t dyn_hits = 0;
    size_t stat_hits = 0;
    for (size_t fi = lo; fi < hi; ++fi) {
      const auto& fe = frames_[fi];
      if (fe.tri_mask.empty())
        continue;
      const Eigen::Vector3d xc = fe.rotation * world + fe.translation;
      const auto& cp = cams_[fe.camera];
      double u = 0.0, v = 0.0;
      if (!ProjectFisheye(xc, cp.fx, cp.fy, cp.cx, cp.cy, cp.k1, cp.k2, cp.k3, cp.k4, u, v))
        continue;
      if (u < 0.0 || v < 0.0 || u >= double(cp.full_w) || v >= double(cp.full_h))
        continue;
      const int gx = std::clamp(int(std::floor(u * cp.sx)), 0, fe.width - 1);
      const int gy = std::clamp(int(std::floor(v * cp.sy)), 0, fe.height - 1);
      const uint8_t state = fe.tri_mask[size_t(gy) * size_t(fe.width) + size_t(gx)];
      if (state == 1)
        ++dyn_hits;
      else if (state == 0) {
        ++stat_hits;
        break;  // Any synchronous static confirmation preserves the point.
      }
    }
    if (dyn_hits > 0 && stat_hits == 0) {
      out_drop[i] = 1;
      sync_culled.fetch_add(1, std::memory_order_relaxed);
    }
  });

  stats_.culled_near_camera += near_culled.load(std::memory_order_relaxed);
  stats_.culled_sync_mask += sync_culled.load(std::memory_order_relaxed);
}

DynamicLasFilterStats DynamicLasFilter::Stats() const { return stats_; }

}  // namespace geosun
