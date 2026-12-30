#include "geometry/dynamic_las_filter.h"
#include "core/image_ops.h"
#include "geometry/supervision.h"
#include "gpu/supervision_kernels.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

namespace geosun {
namespace {
constexpr double kAdjustedGpsEpochShift = 1e9;
constexpr double kMinClockOverlapFraction = 0.10;
constexpr double kClockSpanPaddingSec = 1.0;
constexpr double kZBufUnitM = 0.004;        // 4 mm per uint16 quantum (max ~262.1 m)
constexpr double kZBufInvUnit = 250.0;      // 1.0 / 0.004
constexpr uint16_t kZBufEmpty = 0xFFFFu;
constexpr uint16_t kZBufBridgeTolQ = 64u;   // 0.256 m max span for 1-cell interior scanline bridge
constexpr double kOccBaseMarginM = 0.35;
constexpr double kOccRelMargin = 0.06;
constexpr double kStaticBorderWeight = 0.15;
constexpr double kDynDominanceRatio = 1.15;
constexpr double kFixedPointWeightScale = 1e6;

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

uint16_t QuantizeDepth4mm(double d) noexcept {
  if (!std::isfinite(d) || !(d > 0.0))
    return kZBufEmpty;
  const double q = std::round(d * kZBufInvUnit);
  if (!(q >= 1.0))
    return 1u;
  if (q >= 65534.0)
    return 65534u;
  return static_cast<uint16_t>(q);
}

void AtomicMinU16InWords(std::atomic<uint32_t>* words, size_t idx16, uint16_t val) noexcept {
  std::atomic<uint32_t>& word = words[idx16 >> 1];
  const uint32_t shift = (idx16 & 1u) ? 16u : 0u;
  const uint32_t lane_mask = 0xFFFFu << shift;
  uint32_t cur = word.load(std::memory_order_relaxed);
  for (;;) {
    const uint16_t cur16 = static_cast<uint16_t>((cur >> shift) & 0xFFFFu);
    if (cur16 <= val)
      return;
    const uint32_t next = (cur & ~lane_mask) | (static_cast<uint32_t>(val) << shift);
    if (word.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed))
      return;
  }
}

// Fills isolated 1-cell interior scanline gaps inside static foreground surfaces without
// dilating foreground silhouette edges outward by even a single z-buffer cell.
void SealInteriorZBufGapsInPlace(std::vector<uint16_t>& zbuf, int zw, int zh) {
  if (zw < 3 || zh < 3 || zbuf.size() != static_cast<size_t>(zw) * static_cast<size_t>(zh))
    return;
  const std::vector<uint16_t> src = zbuf;
  for (int y = 1; y + 1 < zh; ++y) {
    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(zw);
    for (int x = 1; x + 1 < zw; ++x) {
      const size_t idx = row + static_cast<size_t>(x);
      if (src[idx] != kZBufEmpty)
        continue;
      uint16_t best = kZBufEmpty;
      const uint16_t zl = src[idx - 1], zr = src[idx + 1];
      if (zl < kZBufEmpty && zr < kZBufEmpty &&
          std::abs(int(zl) - int(zr)) <= int(kZBufBridgeTolQ)) {
        best = std::min<uint16_t>(best, std::max(zl, zr));
      }
      const uint16_t zu = src[idx - static_cast<size_t>(zw)];
      const uint16_t zd = src[idx + static_cast<size_t>(zw)];
      if (zu < kZBufEmpty && zd < kZBufEmpty &&
          std::abs(int(zu) - int(zd)) <= int(kZBufBridgeTolQ)) {
        best = std::min<uint16_t>(best, std::max(zu, zd));
      }
      if (best < kZBufEmpty)
        zbuf[idx] = best;
    }
  }
}

uint64_t HashVoxelKey(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

uint64_t PackVoxelKey(const Eigen::Vector3d& w) noexcept {
  constexpr double kInvVoxel = 1.0 / DynamicLasFilter::kVoxelSizeM;
  constexpr int64_t kAxisBias = int64_t(1) << 20;
  if (!std::isfinite(w.x()) || !std::isfinite(w.y()) || !std::isfinite(w.z()))
    return ~0ULL;
  const double fx = std::floor(w.x() * kInvVoxel);
  const double fy = std::floor(w.y() * kInvVoxel);
  const double fz = std::floor(w.z() * kInvVoxel);
  if (!(fx >= double(-kAxisBias) && fx < double(kAxisBias) && fy >= double(-kAxisBias) &&
        fy < double(kAxisBias) && fz >= double(-kAxisBias) && fz < double(kAxisBias)))
    return ~0ULL;
  const uint64_t ux = static_cast<uint64_t>(static_cast<int64_t>(fx) + kAxisBias);
  const uint64_t uy = static_cast<uint64_t>(static_cast<int64_t>(fy) + kAxisBias);
  const uint64_t uz = static_cast<uint64_t>(static_cast<int64_t>(fz) + kAxisBias);
  return (ux << 42) | (uy << 21) | uz;
}

uint64_t OffsetVoxelKey(uint64_t key, int dx, int dy, int dz) noexcept {
  if (key == ~0ULL)
    return ~0ULL;
  constexpr int64_t kAxisMax = (int64_t(1) << 21) - 1;
  constexpr uint64_t kAxisMask = 0x1FFFFFULL;
  const int64_t ux = static_cast<int64_t>((key >> 42) & kAxisMask) + dx;
  const int64_t uy = static_cast<int64_t>((key >> 21) & kAxisMask) + dy;
  const int64_t uz = static_cast<int64_t>(key & kAxisMask) + dz;
  if (ux < 0 || ux > kAxisMax || uy < 0 || uy > kAxisMax || uz < 0 || uz > kAxisMax)
    return ~0ULL;
  return (static_cast<uint64_t>(ux) << 42) | (static_cast<uint64_t>(uy) << 21) |
         static_cast<uint64_t>(uz);
}

Eigen::Vector3d UnpackVoxelCenter(uint64_t key) noexcept {
  constexpr int64_t kAxisBias = int64_t(1) << 20;
  constexpr uint64_t kAxisMask = 0x1FFFFFULL;
  const int64_t ix = static_cast<int64_t>((key >> 42) & kAxisMask) - kAxisBias;
  const int64_t iy = static_cast<int64_t>((key >> 21) & kAxisMask) - kAxisBias;
  const int64_t iz = static_cast<int64_t>(key & kAxisMask) - kAxisBias;
  return Eigen::Vector3d((double(ix) + 0.5) * DynamicLasFilter::kVoxelSizeM,
                         (double(iy) + 0.5) * DynamicLasFilter::kVoxelSizeM,
                         (double(iz) + 0.5) * DynamicLasFilter::kVoxelSizeM);
}

Eigen::Matrix3d AxisAngleMatrix(const Eigen::Vector3d& w) noexcept {
  const double theta = w.norm();
  if (!(theta > 1e-12))
    return Eigen::Matrix3d::Identity();
  return Eigen::AngleAxisd(theta, w / theta).toRotationMatrix();
}

// Detects when a 3D point at range d (> 3.5 m) projects deep inside the interior of a much
// closer foreground person/operator silhouette (whose apparent 2D mask spans >= 2 * half_span_m
// continuously across all in-domain cardinal directions at depth d, exceeding even full-height
// moving buses/trucks at depth d while reliably catching near-camera operator silhouettes).
bool IsOccludedByForegroundDynamicSilhouette(const uint8_t* tri_mask, int gw, int gh,
                                             double f_grid, int gx, int gy, double d,
                                             double half_span_m = 2.40) noexcept {
  if (!tri_mask || gw <= 0 || gh <= 0 || !(d > 3.50) || !(f_grid > 0.0))
    return false;
  const int max_r = std::max(4, std::min(gw, gh) / 2);
  const int r_px = std::clamp(int(std::ceil((f_grid * half_span_m) / d)) + 3, 4, max_r);
  const int mid_px = std::max(2, r_px / 2);
  const std::array<std::pair<int, int>, 4> dirs{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
  int n_valid = 0;
  int n_dyn = 0;
  for (const auto& [ux, uy] : dirs) {
    const int nx = gx + ux * r_px;
    const int ny = gy + uy * r_px;
    if (nx < 0 || nx >= gw || ny < 0 || ny >= gh)
      continue;
    const uint8_t st = tri_mask[static_cast<size_t>(ny) * static_cast<size_t>(gw) + size_t(nx)];
    if (st == 2)
      continue;
    const int mx = gx + ux * mid_px;
    const int my = gy + uy * mid_px;
    const uint8_t stm = tri_mask[static_cast<size_t>(my) * static_cast<size_t>(gw) + size_t(mx)];
    ++n_valid;
    if (st == 1 && stm == 1)
      ++n_dyn;
  }
  return n_valid >= 3 && n_dyn == n_valid;
}

struct VoxelObsUpdate {
  uint64_t key = ~0ULL;
  uint32_t w_dyn = 0;
  uint32_t w_stat = 0;
  uint32_t w_close_dyn = 0;
  uint32_t w_close_stat = 0;
  float rel_t = std::numeric_limits<float>::quiet_NaN();
  uint8_t hit_bin = 0xFFu;
  uint8_t close_stat_bin = 0xFFu;
  uint8_t close_dyn_bin = 0xFFu;
};

struct VoxelAccEntry {
  uint64_t key = ~0ULL;
  uint64_t w_dyn = 0;
  uint64_t w_stat = 0;
  uint64_t w_close_dyn = 0;
  uint64_t w_close_stat = 0;
  uint64_t close_stat_bins = 0;
  uint64_t close_dyn_bins = 0;
  uint64_t las_hit_bins = 0;
  float min_rel_t = std::numeric_limits<float>::infinity();
  float max_rel_t = -std::numeric_limits<float>::infinity();
};

struct DynamicVoxelMeta {
  uint64_t key = ~0ULL;
  uint64_t w_dyn = 0;
  uint64_t close_dyn_bins = 0;
  uint64_t las_hit_bins = 0;
  float min_rel_t = std::numeric_limits<float>::infinity();
  float max_rel_t = -std::numeric_limits<float>::infinity();
};

class VoxelAccShard {
 public:
  static constexpr size_t kMaxCapacity = 262144;  // 64 shards * 262144 * 72 B ~= 1152 MiB ceiling

  VoxelAccShard() { Reset(4096); }

  void Accumulate(const VoxelObsUpdate& u) {
    if (u.key == ~0ULL)
      return;
    if ((used_ + 1) * 4 >= table_.size() * 3 && table_.size() < kMaxCapacity)
      Rehash(table_.size() * 2);
    const size_t mask = table_.size() - 1;
    // Shift off the low 6 shard-partition bits so all buckets inside the shard are reachable.
    size_t pos = static_cast<size_t>(HashVoxelKey(u.key) >> 6) & mask;
    for (size_t probe = 0; probe < table_.size(); ++probe) {
      auto& slot = table_[pos];
      if (slot.key == u.key) {
        MergeInto(slot, u);
        return;
      }
      if (slot.key == ~0ULL) {
        if ((used_ + 1) * 4 >= kMaxCapacity * 3 && table_.size() == kMaxCapacity) {
          ++overflow_voxels_;
          return;  // Bounded-memory cap reached: record overflow and skip unseen voxel.
        }
        slot = VoxelAccEntry{};
        slot.key = u.key;
        ++used_;
        MergeInto(slot, u);
        return;
      }
      pos = (pos + 1) & mask;
    }
  }

  uint64_t OverflowVoxels() const noexcept { return overflow_voxels_; }

  void CollectDynamicKeys(std::vector<uint64_t>& out,
                          std::vector<DynamicVoxelMeta>& meta_out,
                          std::vector<uint64_t>& close_seed_out,
                          std::vector<DynamicVoxelMeta>& far_only_out) const {
    for (const auto& e : table_) {
      if (e.key == ~0ULL)
        continue;
      // Permanent static residency guard: any episode bin where the 6 cm voxel was observed as
      // confident static interior within <= kCloseRangeMaxM + 0.50 m without close dynamic
      // contention in that bin protects the voxel as permanent static geometry (e.g. empty wooden
      // bench).
      const uint64_t pure_close_stat = e.close_stat_bins & ~e.close_dyn_bins;
      if (pure_close_stat != 0ULL)
        continue;
      const bool dyn_dominates = (e.w_dyn * 100ULL > e.w_stat * 115ULL);
      // Require close-range dynamic evidence to outweigh close-range static evidence inside the
      // same coarse time bin before overriding far-range (> 9 m) misses, so a 1-frame close-range
      // mask graze cannot cull a single-pass static surface confirmed cleanly in neighboring frames.
      const bool close_dyn_dominates = (e.w_close_dyn * 100ULL > e.w_close_stat * 115ULL);
      const bool close_dyn_far_miss =
          (e.close_dyn_bins != 0ULL && pure_close_stat == 0ULL && close_dyn_dominates &&
           e.w_dyn * 100ULL >= e.w_stat * 15ULL);
      const DynamicVoxelMeta meta{e.key,           e.w_dyn,     e.close_dyn_bins,
                                  e.las_hit_bins,  e.min_rel_t, e.max_rel_t};
      if (dyn_dominates || close_dyn_far_miss) {
        out.push_back(e.key);
        meta_out.push_back(meta);
        if (e.close_dyn_bins != 0ULL)
          close_seed_out.push_back(e.key);
      } else if (e.close_stat_bins == 0ULL) {
        // Voxel was NEVER observed as confident static within close range (<= 9.0 m) across ANY
        // episode; eligible for triangle-inequality posture-sway closure around close-confirmed
        // dynamic voxels (<= 8.5 m + 0.18 m < 9.0 m).
        far_only_out.push_back(meta);
      }
    }
  }

 private:
  static void MergeInto(VoxelAccEntry& dst, const VoxelObsUpdate& u) noexcept {
    dst.w_dyn += u.w_dyn;
    dst.w_stat += u.w_stat;
    dst.w_close_dyn += u.w_close_dyn;
    dst.w_close_stat += u.w_close_stat;
    if (u.hit_bin < 64u)
      dst.las_hit_bins |= (uint64_t(1) << u.hit_bin);
    if (std::isfinite(u.rel_t)) {
      dst.min_rel_t = std::min(dst.min_rel_t, u.rel_t);
      dst.max_rel_t = std::max(dst.max_rel_t, u.rel_t);
    }
    if (u.close_stat_bin < 64u)
      dst.close_stat_bins |= (uint64_t(1) << u.close_stat_bin);
    if (u.close_dyn_bin < 64u)
      dst.close_dyn_bins |= (uint64_t(1) << u.close_dyn_bin);
  }

  void Reset(size_t cap) {
    table_.assign(cap, VoxelAccEntry{});
    used_ = 0;
    overflow_voxels_ = 0;
  }

  void Rehash(size_t new_cap) {
    std::vector<VoxelAccEntry> old = std::move(table_);
    table_.assign(new_cap, VoxelAccEntry{});
    const size_t mask = new_cap - 1;
    for (const auto& item : old) {
      if (item.key == ~0ULL)
        continue;
      size_t pos = static_cast<size_t>(HashVoxelKey(item.key) >> 6) & mask;
      while (table_[pos].key != ~0ULL)
        pos = (pos + 1) & mask;
      table_[pos] = item;
    }
  }

  std::vector<VoxelAccEntry> table_;
  size_t used_ = 0;
  uint64_t overflow_voxels_ = 0;
};
}  // namespace

void DynamicLasFilter::DynamicVoxelSet::Build(const std::vector<uint64_t>& dyn_keys) {
  keys.clear();
  mask = 0;
  count = 0;
  if (dyn_keys.empty())
    return;
  size_t cap = 64;
  while (cap < dyn_keys.size() * 2)
    cap <<= 1;
  keys.assign(cap, ~0ULL);
  mask = static_cast<uint64_t>(cap - 1);
  for (const uint64_t k : dyn_keys) {
    if (k == ~0ULL)
      continue;
    size_t pos = static_cast<size_t>(HashVoxelKey(k) & mask);
    while (keys[pos] != ~0ULL && keys[pos] != k)
      pos = (pos + 1) & static_cast<size_t>(mask);
    if (keys[pos] == ~0ULL) {
      keys[pos] = k;
      ++count;
    }
  }
}

bool DynamicLasFilter::DynamicVoxelSet::Contains(uint64_t key) const noexcept {
  if (count == 0 || key == ~0ULL || keys.empty())
    return false;
  size_t pos = static_cast<size_t>(HashVoxelKey(key) & mask);
  for (;;) {
    const uint64_t cur = keys[pos];
    if (cur == key)
      return true;
    if (cur == ~0ULL)
      return false;
    pos = (pos + 1) & static_cast<size_t>(mask);
  }
}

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
          {"voxel_table_overflow", voxel_table_overflow},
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
    const auto [zw, zh] = GridSizeForCamera(cam, kZBufMaxSize);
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
    cams_[c].zbuf_w = zw;
    cams_[c].zbuf_h = zh;
    cams_[c].sx = cam.width > 0 ? double(gw) / double(cam.width) : 1.0;
    cams_[c].sy = cam.height > 0 ? double(gh) / double(cam.height) : 1.0;
    cams_[c].zsx = cam.width > 0 ? double(zw) / double(cam.width) : 1.0;
    cams_[c].zsy = cam.height > 0 ? double(zh) / double(cam.height) : 1.0;

    const fs::path rig_path = RigMaskCacheFile(masks_dir, int(c));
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
    const fs::path mpath = MaskCacheFile(masks_dir, id);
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

  frames_.resize(reg_ids.size());
  ParallelFor(reg_ids.size(), workers, 8, [&](size_t i) {
    const uint32_t id = reg_ids[i];
    const auto& exp = scene.images[id];
    const auto& img = uncropped_model.images[id];
    const uint32_t c = img.camera;

    FrameEntry fe;
    fe.image_id = id;
    fe.camera = c;
    fe.week_sec = exp.seconds + time_offset_s;
    fe.full_gps = ExposureTime(exp) + time_offset_s;
    fe.sort_time = fe.week_sec;
    fe.rotation = img.pose.Rotation().toRotationMatrix();
    fe.translation = img.pose.Translation();
    fe.center = img.pose.Center();
    fe.zbuf_w = cams_[c].zbuf_w;
    fe.zbuf_h = cams_[c].zbuf_h;
    if (!down_masks[i].Empty()) {
      const int gw = cams_[c].grid_w;
      const int gh = cams_[c].grid_h;
      fe.width = gw;
      fe.height = gh;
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
      // Mark 1-grid-px static border adjacent to dynamic (state==1) as state==3 so quantization
      // jitter on dynamic silhouettes neither self-occludes static_zbuf nor vetoes close dynamic hits.
      for (int y = 0; y < gh; ++y) {
        const int y0 = std::max(0, y - 1), y1 = std::min(gh - 1, y + 1);
        for (int x = 0; x < gw; ++x) {
          const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(gw) + static_cast<size_t>(x);
          if (fe.tri_mask[idx] != 0)
            continue;
          const int x0 = std::max(0, x - 1), x1 = std::min(gw - 1, x + 1);
          bool near_dyn = false;
          for (int ny = y0; ny <= y1 && !near_dyn; ++ny) {
            const size_t r = static_cast<size_t>(ny) * static_cast<size_t>(gw);
            for (int nx = x0; nx <= x1; ++nx) {
              if (fe.tri_mask[r + static_cast<size_t>(nx)] == 1) {
                near_dyn = true;
                break;
              }
            }
          }
          if (near_dyn)
            fe.tri_mask[idx] = 3;
        }
      }
    }
    frames_[i] = std::move(fe);
  });
  RebuildImageFrameIndex();
}

void DynamicLasFilter::RebuildImageFrameIndex() {
  uint32_t max_id = 0;
  for (const auto& fe : frames_)
    max_id = std::max(max_id, fe.image_id);
  image_to_frame_.assign(frames_.empty() ? 0 : (static_cast<size_t>(max_id) + 1u), ~size_t(0));
  for (size_t i = 0; i < frames_.size(); ++i)
    image_to_frame_[frames_[i].image_id] = i;
}

void DynamicLasFilter::DetectClockModeImpl(const LasHeader& header, size_t count,
                                           const std::function<double(size_t)>& time_at) {
  if (frames_.empty() || (header.format != 1 && header.format != 3 && header.format < 6)) {
    clock_checked_ = true;
    stats_.synced_gps_time = false;
    stats_.clock_mode = "none";
    return;
  }
  if (count == 0)
    return;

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

  const size_t max_samples = std::min<size_t>(count, 4096);
  const size_t stride = std::max<size_t>(1, count / std::max<size_t>(1, max_samples));
  size_t finite_count = 0;
  for (size_t i = 0; i < count; i += stride) {
    const double t = time_at(i);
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
  RebuildImageFrameIndex();
}

void DynamicLasFilter::DetectClockMode(const LasHeader& header,
                                       const std::vector<LasPoint>& chunk) {
  DetectClockModeImpl(header, chunk.size(), [&](size_t i) { return chunk[i].gps_time; });
}

void DynamicLasFilter::PrepareClockModeFromRelIntervals(const LasHeader& header, double gps_t0,
                                                        const Vec2f* gps_intervals, size_t count) {
  if (clock_checked_)
    return;
  DetectClockModeImpl(header, gps_intervals ? count : 0, [&](size_t i) {
    const float r = gps_intervals[i].x;
    return std::isfinite(r) ? (gps_t0 + double(r)) : std::numeric_limits<double>::quiet_NaN();
  });
}

bool DynamicLasFilter::IsOccludedByStatic(const FrameEntry& fe, double u, double v,
                                          double d) const noexcept {
  if (fe.static_zbuf.empty() || fe.zbuf_w <= 0 || fe.zbuf_h <= 0)
    return false;
  const auto& cp = cams_[fe.camera];
  const int zx = std::clamp(int(std::floor(u * cp.zsx)), 0, fe.zbuf_w - 1);
  const int zy = std::clamp(int(std::floor(v * cp.zsy)), 0, fe.zbuf_h - 1);
  const uint16_t zq =
      fe.static_zbuf[static_cast<size_t>(zy) * static_cast<size_t>(fe.zbuf_w) + static_cast<size_t>(zx)];
  if (zq >= kZBufEmpty)
    return false;
  const double d_occ = double(zq) * kZBufUnitM;
  return d > d_occ + std::max(kOccBaseMarginM, kOccRelMargin * d);
}

void DynamicLasFilter::FinalizeClockCheckUnsynced() noexcept {
  if (clock_checked_)
    return;
  clock_checked_ = true;
  stats_.synced_gps_time = false;
  if (stats_.clock_mode.empty() || stats_.clock_mode == "none")
    stats_.clock_mode = "unsynced";
}

void DynamicLasFilter::PrimeFromPackedCache(const LasHeader& header, const fs::path& coords_path,
                                            const fs::path& gpstime_path, double gps_t0,
                                            uint64_t count, int workers) {
  if (voxel_table_primed_ || (clock_checked_ && !stats_.synced_gps_time))
    return;
  if (frames_.empty() || (header.format != 1 && header.format != 3 && header.format < 6)) {
    clock_checked_ = true;
    stats_.synced_gps_time = false;
    stats_.clock_mode = "none";
    return;
  }
  if (count == 0 || coords_path.empty() || gpstime_path.empty()) {
    FinalizeClockCheckUnsynced();
    return;
  }

  constexpr uint64_t kStreamChunk = 2000000ULL;
  const size_t buf_cap = static_cast<size_t>(std::min<uint64_t>(kStreamChunk, count));
  std::vector<float> gbuf(buf_cap);

  // 1) Lock clock mode across streaming GPS time chunks (handles lead-in chunks cleanly).
  if (!clock_checked_) {
    std::vector<char> gps_io(4ULL << 20);
    std::ifstream gps_in;
    gps_in.rdbuf()->pubsetbuf(gps_io.data(), std::streamsize(gps_io.size()));
    gps_in.open(gpstime_path, std::ios::binary);
    if (!gps_in)
      throw std::runtime_error("Cannot read LAS GPS cache for dynamic filter priming");
    for (uint64_t off = 0; off < count && !clock_checked_; off += kStreamChunk) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(kStreamChunk, count - off));
      if (!gps_in.read(reinterpret_cast<char*>(gbuf.data()), std::streamsize(n * sizeof(float))))
        throw std::runtime_error("Truncated LAS GPS cache during clock probing");
      DetectClockModeImpl(header, n, [&](size_t i) {
        const float r = gbuf[i];
        return std::isfinite(r) ? (gps_t0 + double(r)) : std::numeric_limits<double>::quiet_NaN();
      });
    }
    if (!clock_checked_)
      FinalizeClockCheckUnsynced();
  }
  if (!stats_.synced_gps_time || frame_times_.empty())
    return;

  const int n_workers =
      workers > 0 ? workers : std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  std::vector<Vec3i> cbuf(buf_cap);
  constexpr double kNearR2 = kNearCameraRadiusM * kNearCameraRadiusM;

  // 2) Pass 1: Build per-frame coarse foreground static z-buffers from confident static hits.
  struct AtomicZBuf {
    size_t n16 = 0;
    size_t n_words = 0;
    std::unique_ptr<std::atomic<uint32_t>[]> words;
  };
  std::vector<AtomicZBuf> atomic_zbufs(frames_.size());
  for (size_t fi = 0; fi < frames_.size(); ++fi) {
    const auto& fe = frames_[fi];
    if (fe.tri_mask.empty() || fe.zbuf_w <= 0 || fe.zbuf_h <= 0)
      continue;
    auto& az = atomic_zbufs[fi];
    az.n16 = static_cast<size_t>(fe.zbuf_w) * static_cast<size_t>(fe.zbuf_h);
    az.n_words = (az.n16 + 1u) / 2u;
    az.words = std::make_unique<std::atomic<uint32_t>[]>(az.n_words);
    for (size_t w = 0; w < az.n_words; ++w)
      az.words[w].store(0xFFFFFFFFu, std::memory_order_relaxed);
  }

  {
    std::vector<char> c_io(4ULL << 20), g_io(4ULL << 20);
    std::ifstream c_in, g_in;
    c_in.rdbuf()->pubsetbuf(c_io.data(), std::streamsize(c_io.size()));
    g_in.rdbuf()->pubsetbuf(g_io.data(), std::streamsize(g_io.size()));
    c_in.open(coords_path, std::ios::binary);
    g_in.open(gpstime_path, std::ios::binary);
    if (!c_in || !g_in)
      throw std::runtime_error("Cannot open LAS caches for static occlusion priming");

    for (uint64_t off = 0; off < count; off += kStreamChunk) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(kStreamChunk, count - off));
      if (!c_in.read(reinterpret_cast<char*>(cbuf.data()), std::streamsize(n * sizeof(Vec3i))) ||
          !g_in.read(reinterpret_cast<char*>(gbuf.data()), std::streamsize(n * sizeof(float))))
        throw std::runtime_error("Truncated LAS caches during static occlusion priming");

      ParallelFor(n, n_workers, 8192, [&](size_t i) {
        const float rel = gbuf[i];
        if (!std::isfinite(rel))
          return;
        const double tp = gps_t0 + double(rel);
        const auto lo_it =
            std::lower_bound(frame_times_.begin(), frame_times_.end(), tp - kSyncWindowSec);
        if (lo_it == frame_times_.end() || *lo_it > tp + kSyncWindowSec)
          return;
        const size_t lo = static_cast<size_t>(lo_it - frame_times_.begin());
        LasPoint tmp;
        tmp.raw = {cbuf[i].x, cbuf[i].y, cbuf[i].z};
        const Eigen::Vector3d world = LasCoordinates(header, tmp);
        size_t hi = lo;
        while (hi < frames_.size() && frame_times_[hi] <= tp + kSyncWindowSec) {
          if ((world - frames_[hi].center).squaredNorm() < kNearR2)
            return;
          ++hi;
        }
        for (size_t fi = lo; fi < hi; ++fi) {
          const auto& fe = frames_[fi];
          auto& az = atomic_zbufs[fi];
          if (!az.words)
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
          const uint8_t state =
              fe.tri_mask[static_cast<size_t>(gy) * static_cast<size_t>(fe.width) +
                          static_cast<size_t>(gx)];
          if (state != 0)
            continue;
          const uint16_t zq = QuantizeDepth4mm(xc.norm());
          if (zq >= kZBufEmpty)
            continue;
          const int zx = std::clamp(int(std::floor(u * cp.zsx)), 0, fe.zbuf_w - 1);
          const int zy = std::clamp(int(std::floor(v * cp.zsy)), 0, fe.zbuf_h - 1);
          const size_t zidx =
              static_cast<size_t>(zy) * static_cast<size_t>(fe.zbuf_w) + static_cast<size_t>(zx);
          AtomicMinU16InWords(az.words.get(), zidx, zq);
        }
      });
    }
  }

  ParallelFor(frames_.size(), n_workers, 4, [&](size_t fi) {
    auto& fe = frames_[fi];
    auto& az = atomic_zbufs[fi];
    if (!az.words)
      return;
    fe.static_zbuf.resize(az.n16, kZBufEmpty);
    for (size_t k = 0; k < az.n16; ++k) {
      const uint32_t w = az.words[k >> 1].load(std::memory_order_relaxed);
      fe.static_zbuf[k] = static_cast<uint16_t>((k & 1u) ? ((w >> 16) & 0xFFFFu) : (w & 0xFFFFu));
    }
    az.words.reset();
    SealInteriorZBufGapsInPlace(fe.static_zbuf, fe.zbuf_w, fe.zbuf_h);
  });
  atomic_zbufs.clear();

  // 3) Pass 2: Accumulate unoccluded 1/d^2 solid-angle evidence into 64 sharded 6 cm voxel tables.
  const double t_span_lo = frame_times_.front() - kSyncWindowSec;
  const double t_span_hi = frame_times_.back() + kSyncWindowSec;
  const double bin_dt = std::max(4.0, (t_span_hi - t_span_lo) / 64.0);
  constexpr size_t kNumShards = 64;
  std::vector<VoxelAccShard> shards(kNumShards);
  std::vector<VoxelObsUpdate> chunk_updates;

  {
    std::vector<char> c_io(4ULL << 20), g_io(4ULL << 20);
    std::ifstream c_in, g_in;
    c_in.rdbuf()->pubsetbuf(c_io.data(), std::streamsize(c_io.size()));
    g_in.rdbuf()->pubsetbuf(g_io.data(), std::streamsize(g_io.size()));
    c_in.open(coords_path, std::ios::binary);
    g_in.open(gpstime_path, std::ios::binary);
    if (!c_in || !g_in)
      throw std::runtime_error("Cannot open LAS caches for 3D voxel dynamic priming");

    for (uint64_t off = 0; off < count; off += kStreamChunk) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(kStreamChunk, count - off));
      if (!c_in.read(reinterpret_cast<char*>(cbuf.data()), std::streamsize(n * sizeof(Vec3i))) ||
          !g_in.read(reinterpret_cast<char*>(gbuf.data()), std::streamsize(n * sizeof(float))))
        throw std::runtime_error("Truncated LAS caches during 3D voxel dynamic priming");

      chunk_updates.assign(n, VoxelObsUpdate{});
      ParallelFor(n, n_workers, 8192, [&](size_t i) {
        const float rel = gbuf[i];
        if (!std::isfinite(rel))
          return;
        const double tp = gps_t0 + double(rel);
        const auto lo_it =
            std::lower_bound(frame_times_.begin(), frame_times_.end(), tp - kSyncWindowSec);
        if (lo_it == frame_times_.end() || *lo_it > tp + kSyncWindowSec)
          return;
        const size_t lo = static_cast<size_t>(lo_it - frame_times_.begin());
        LasPoint tmp;
        tmp.raw = {cbuf[i].x, cbuf[i].y, cbuf[i].z};
        const Eigen::Vector3d world = LasCoordinates(header, tmp);
        size_t hi = lo;
        while (hi < frames_.size() && frame_times_[hi] <= tp + kSyncWindowSec) {
          if ((world - frames_[hi].center).squaredNorm() < kNearR2)
            return;
          ++hi;
        }
        const uint64_t vkey = PackVoxelKey(world);
        if (vkey == ~0ULL)
          return;

        double w_dyn = 0.0;
        double w_stat = 0.0;
        double w_close_dyn = 0.0;
        double w_close_stat = 0.0;
        bool saw_close_stat = false;
        bool saw_close_dyn = false;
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
          const double d2 = xc.squaredNorm();
          const double d = std::sqrt(d2);
          if (IsOccludedByStatic(fe, u, v, d))
            continue;
          const int gx = std::clamp(int(std::floor(u * cp.sx)), 0, fe.width - 1);
          const int gy = std::clamp(int(std::floor(v * cp.sy)), 0, fe.height - 1);
          const uint8_t state =
              fe.tri_mask[static_cast<size_t>(gy) * static_cast<size_t>(fe.width) +
                          static_cast<size_t>(gx)];
          const double f_fe_grid = 0.5 * (cp.fx * cp.sx + cp.fy * cp.sy);
          if (state == 1 && IsOccludedByForegroundDynamicSilhouette(
                                fe.tri_mask.data(), fe.width, fe.height, f_fe_grid, gx, gy, d)) {
            continue;
          }
          const double w = 1.0 / std::max(d2, 0.25);
          if (state == 1) {
            w_dyn += w;
            if (d <= kCloseRangeMaxM) {
              saw_close_dyn = true;
              w_close_dyn += w;
            }
          } else if (state == 0) {
            w_stat += w;
            // +0.50 m triangle-inequality margin over kCloseRangeMaxM (8.50 + 0.18 < 9.00 m) so
            // every genuine static surface adjacent to a close-observed dynamic seed falls strictly
            // inside close_stat protection.
            if (d <= kCloseRangeMaxM + 0.50) {
              saw_close_stat = true;
              w_close_stat += w;
            }
          } else if (state == 3) {
            w_stat += kStaticBorderWeight * w;
            if (d <= kCloseRangeMaxM + 0.50)
              w_close_stat += kStaticBorderWeight * w;
          }
        }
        if (!(w_dyn > 0.0 || w_stat > 0.0))
          return;
        const int tbin = std::clamp(int(std::floor((tp - t_span_lo) / bin_dt)), 0, 63);
        VoxelObsUpdate upd;
        upd.key = vkey;
        upd.w_dyn = static_cast<uint32_t>(
            std::min<double>(double(std::numeric_limits<uint32_t>::max()),
                             std::round(w_dyn * kFixedPointWeightScale)));
        upd.w_stat = static_cast<uint32_t>(
            std::min<double>(double(std::numeric_limits<uint32_t>::max()),
                             std::round(w_stat * kFixedPointWeightScale)));
        upd.w_close_dyn = static_cast<uint32_t>(
            std::min<double>(double(std::numeric_limits<uint32_t>::max()),
                             std::round(w_close_dyn * kFixedPointWeightScale)));
        upd.w_close_stat = static_cast<uint32_t>(
            std::min<double>(double(std::numeric_limits<uint32_t>::max()),
                             std::round(w_close_stat * kFixedPointWeightScale)));
        upd.rel_t = rel;
        upd.hit_bin = static_cast<uint8_t>(tbin);
        if (saw_close_stat)
          upd.close_stat_bin = static_cast<uint8_t>(tbin);
        if (saw_close_dyn)
          upd.close_dyn_bin = static_cast<uint8_t>(tbin);
        chunk_updates[i] = upd;
      });

      // Partition into 64 independent shards without locks or atomics (100% deterministic integer math).
      std::array<std::vector<uint32_t>, kNumShards> shard_indices;
      for (auto& vec : shard_indices)
        vec.reserve(n / kNumShards + 64);
      for (size_t i = 0; i < n; ++i) {
        const uint64_t k = chunk_updates[i].key;
        if (k != ~0ULL)
          shard_indices[static_cast<size_t>(HashVoxelKey(k)) & (kNumShards - 1)].push_back(
              static_cast<uint32_t>(i));
      }
      ParallelFor(kNumShards, n_workers, 1, [&](size_t s) {
        auto& shard = shards[s];
        for (const uint32_t idx : shard_indices[s])
          shard.Accumulate(chunk_updates[idx]);
      });
    }
  }
  std::vector<VoxelObsUpdate>().swap(chunk_updates);

  std::vector<uint64_t> dyn_keys;
  std::vector<DynamicVoxelMeta> dyn_meta;
  std::vector<uint64_t> close_seed_keys;
  std::vector<DynamicVoxelMeta> far_only_meta;
  uint64_t total_overflow = 0;
  for (const auto& shard : shards) {
    total_overflow += shard.OverflowVoxels();
    shard.CollectDynamicKeys(dyn_keys, dyn_meta, close_seed_keys, far_only_meta);
  }
  stats_.voxel_table_overflow += total_overflow;
  std::vector<VoxelAccShard>().swap(shards);

  // Triangle-inequality posture-sway closure: non-rigid dynamic bodies (e.g. seated people swaying
  // 6-15 cm between passes) can receive sparse far-pass (>= 11 m) LiDAR returns in 1-2 neighboring
  // 6 cm voxels that had zero hits during the close pass (<= 8.5 m). Because every genuine static
  // surface within 0.18 m (r^2 <= 9 voxels) of a <= 8.5 m close-observed dynamic voxel lies within
  // <= 8.68 m < 9.00 m of the close trajectory, genuine nearby static surfaces have
  // close_stat_bins != 0 and are strictly excluded from far_only_meta.
  if (!close_seed_keys.empty() && !far_only_meta.empty()) {
    DynamicVoxelSet close_seed_set;
    close_seed_set.Build(close_seed_keys);
    std::vector<uint64_t>().swap(close_seed_keys);
    for (const auto& fm : far_only_meta) {
      bool near_close_dyn = false;
      for (int dz = -2; dz <= 2 && !near_close_dyn; ++dz) {
        for (int dy = -2; dy <= 2 && !near_close_dyn; ++dy) {
          for (int dx = -2; dx <= 2; ++dx) {
            const int r2 = dx * dx + dy * dy + dz * dz;
            if (r2 == 0 || r2 > 9)
              continue;
            const uint64_t nk = OffsetVoxelKey(fm.key, dx, dy, dz);
            if (nk != ~0ULL && close_seed_set.Contains(nk)) {
              near_close_dyn = true;
              break;
            }
          }
        }
      }
      if (near_close_dyn) {
        dyn_keys.push_back(fm.key);
        dyn_meta.push_back(fm);
      }
    }
  }
  std::vector<uint64_t>().swap(close_seed_keys);
  std::vector<DynamicVoxelMeta>().swap(far_only_meta);

  dynamic_voxels_.Build(dyn_keys);

  // 4) Build 4D active-occupancy clusters (3D r^2 <= 9 spatial grouping + multi-episode temporal
  //    automaton split strictly at close-static / synchronous LiDAR pass-through CLEAR observations)
  //    for 3D -> 2D synchronous dynamic mask & supervision consistency.
  dynamic_clusters_.clear();
  if (!dyn_meta.empty()) {
    std::sort(dyn_meta.begin(), dyn_meta.end(),
              [](const DynamicVoxelMeta& a, const DynamicVoxelMeta& b) { return a.key < b.key; });
    size_t write_u = 0;
    for (size_t i = 0; i < dyn_meta.size(); ++i) {
      if (write_u > 0 && dyn_meta[i].key == dyn_meta[write_u - 1].key) {
        auto& dst = dyn_meta[write_u - 1];
        dst.w_dyn += dyn_meta[i].w_dyn;
        dst.close_dyn_bins |= dyn_meta[i].close_dyn_bins;
        dst.las_hit_bins |= dyn_meta[i].las_hit_bins;
        dst.min_rel_t = std::min(dst.min_rel_t, dyn_meta[i].min_rel_t);
        dst.max_rel_t = std::max(dst.max_rel_t, dyn_meta[i].max_rel_t);
      } else {
        dyn_meta[write_u++] = dyn_meta[i];
      }
    }
    dyn_meta.resize(write_u);

    size_t map_cap = 64;
    while (map_cap < dyn_meta.size() * 2)
      map_cap <<= 1;
    const uint64_t map_mask = static_cast<uint64_t>(map_cap - 1);
    std::vector<int32_t> key_to_idx(map_cap, -1);
    for (size_t i = 0; i < dyn_meta.size(); ++i) {
      size_t pos = static_cast<size_t>(HashVoxelKey(dyn_meta[i].key) & map_mask);
      while (key_to_idx[pos] >= 0)
        pos = (pos + 1) & static_cast<size_t>(map_mask);
      key_to_idx[pos] = static_cast<int32_t>(i);
    }
    auto lookup_meta_idx = [&](uint64_t key) noexcept -> int32_t {
      if (key == ~0ULL)
        return -1;
      size_t pos = static_cast<size_t>(HashVoxelKey(key) & map_mask);
      for (;;) {
        const int32_t idx = key_to_idx[pos];
        if (idx < 0)
          return -1;
        if (dyn_meta[static_cast<size_t>(idx)].key == key)
          return idx;
        pos = (pos + 1) & static_cast<size_t>(map_mask);
      }
    };

    struct ClusterCandidate {
      DynamicCluster cluster;
      std::vector<std::pair<double, double>> exact_las_ivs;
      uint64_t multi_pass_las_bins = 0;
      bool has_close_dyn = false;
      double min_rel = std::numeric_limits<double>::infinity();
      double max_rel = -std::numeric_limits<double>::infinity();
    };
    std::vector<ClusterCandidate> candidates;
    std::vector<uint8_t> visited(dyn_meta.size(), 0);
    std::vector<size_t> bfs_q;
    std::vector<std::pair<double, double>> raw_las_ivs;
    std::vector<std::pair<double, double>> exact_las_ivs;
    constexpr double kMaxClusterR2 = kMaxClusterRadiusM * kMaxClusterRadiusM;
    for (size_t seed = 0; seed < dyn_meta.size(); ++seed) {
      if (visited[seed])
        continue;
      visited[seed] = 1;
      bfs_q.clear();
      bfs_q.push_back(seed);
      const Eigen::Vector3d seed_pos = UnpackVoxelCenter(dyn_meta[seed].key);

      uint64_t total_w_dyn = 0;
      uint64_t multi_pass_las_bins = 0;
      bool has_close_dyn = false;
      double min_rel = std::numeric_limits<double>::infinity();
      double max_rel = -std::numeric_limits<double>::infinity();
      raw_las_ivs.clear();

      for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
        const auto& cur = dyn_meta[bfs_q[qi]];
        total_w_dyn += cur.w_dyn;
        if (cur.close_dyn_bins != 0ULL)
          has_close_dyn = true;
        const bool cur_has_t = std::isfinite(cur.min_rel_t) && std::isfinite(cur.max_rel_t);
        const float cur_span = cur_has_t ? (cur.max_rel_t - cur.min_rel_t) : 0.0f;
        if (cur_has_t) {
          min_rel = std::min(min_rel, double(cur.min_rel_t));
          max_rel = std::max(max_rel, double(cur.max_rel_t));
          const double t0 = gps_t0 + double(cur.min_rel_t);
          const double t1 = gps_t0 + double(cur.max_rel_t);
          if (cur_span <= 3.0f) {
            raw_las_ivs.emplace_back(t0, t1);
          } else {
            raw_las_ivs.emplace_back(t0, t0);
            raw_las_ivs.emplace_back(t1, t1);
            multi_pass_las_bins |= cur.las_hit_bins;
          }
        }

        for (int dz = -3; dz <= 3; ++dz) {
          for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
              const int r2 = dx * dx + dy * dy + dz * dz;
              if (r2 == 0 || r2 > 9)
                continue;
              const uint64_t nk = OffsetVoxelKey(cur.key, dx, dy, dz);
              const int32_t nidx = lookup_meta_idx(nk);
              if (nidx < 0 || visited[static_cast<size_t>(nidx)])
                continue;
              const Eigen::Vector3d npos = UnpackVoxelCenter(nk);
              if ((npos - seed_pos).squaredNorm() > kMaxClusterR2)
                continue;
              const auto& nxt = dyn_meta[static_cast<size_t>(nidx)];
              const bool nxt_has_t = std::isfinite(nxt.min_rel_t) && std::isfinite(nxt.max_rel_t);
              const bool time_compat =
                  !cur_has_t || !nxt_has_t || (cur_span > 4.0f) ||
                  ((nxt.max_rel_t - nxt.min_rel_t) > 4.0f) ||
                  ((cur.close_dyn_bins != 0ULL) != (nxt.close_dyn_bins != 0ULL)) ||
                  (cur.min_rel_t <= nxt.max_rel_t + 3.0f && nxt.min_rel_t <= cur.max_rel_t + 3.0f);
              if (!time_compat)
                continue;
              visited[static_cast<size_t>(nidx)] = 1;
              bfs_q.push_back(static_cast<size_t>(nidx));
            }
          }
        }
      }

      if (bfs_q.size() < 2 && !has_close_dyn && total_w_dyn < 20000ULL)
        continue;

      exact_las_ivs.clear();
      if (!raw_las_ivs.empty()) {
        std::sort(raw_las_ivs.begin(), raw_las_ivs.end());
        for (const auto& [lo, hi] : raw_las_ivs) {
          if (!exact_las_ivs.empty() && lo <= exact_las_ivs.back().second + 2.0 * kSyncWindowSec) {
            exact_las_ivs.back().second = std::max(exact_las_ivs.back().second, hi);
          } else {
            exact_las_ivs.emplace_back(lo, hi);
          }
        }
      }

      ClusterCandidate cand;
      cand.cluster.voxels.reserve(bfs_q.size());
      Eigen::Vector3d sum_pos = Eigen::Vector3d::Zero();
      for (const size_t vi : bfs_q) {
        const Eigen::Vector3d p = UnpackVoxelCenter(dyn_meta[vi].key);
        cand.cluster.voxels.push_back(p);
        sum_pos += p;
      }
      cand.cluster.center = sum_pos / double(cand.cluster.voxels.size());
      double max_r2 = 0.0;
      for (const auto& p : cand.cluster.voxels)
        max_r2 = std::max(max_r2, (p - cand.cluster.center).squaredNorm());
      cand.cluster.radius = std::sqrt(max_r2) + 0.87 * kVoxelSizeM;
      cand.exact_las_ivs = exact_las_ivs;
      cand.multi_pass_las_bins = multi_pass_las_bins;
      cand.has_close_dyn = has_close_dyn;
      cand.min_rel = min_rel;
      cand.max_rel = max_rel;
      candidates.push_back(std::move(cand));
    }

    auto passthrough_deeper_in_zbuf = [&](const FrameEntry& fe, const CamParams& cp, double u,
                                          double v, double d) noexcept -> bool {
      if (fe.static_zbuf.empty() || fe.zbuf_w <= 0 || fe.zbuf_h <= 0)
        return false;
      const double pass_thresh = d + std::max(0.35, 0.05 * d);
      if (d <= kCloseRangeMaxM + 1.50) {
        const int zx = std::clamp(int(std::floor(u * cp.zsx)), 0, fe.zbuf_w - 1);
        const int zy = std::clamp(int(std::floor(v * cp.zsy)), 0, fe.zbuf_h - 1);
        const uint16_t zq =
            fe.static_zbuf[static_cast<size_t>(zy) * static_cast<size_t>(fe.zbuf_w) +
                           static_cast<size_t>(zx)];
        return zq < kZBufEmpty && double(zq) * kZBufUnitM > pass_thresh;
      }
      // Beyond 10 m each 256x256 z-buffer cell spans >= 12-25 cm; require a unanimous 2x2 deeper
      // block so a single laser beam grazing past a narrow limb cannot falsely clear the voxel.
      const double fx_z = u * cp.zsx - 0.5;
      const double fy_z = v * cp.zsy - 0.5;
      const int zx0 = std::clamp(int(std::floor(fx_z)), 0, fe.zbuf_w - 1);
      const int zy0 = std::clamp(int(std::floor(fy_z)), 0, fe.zbuf_h - 1);
      const int zx1 = std::min(zx0 + 1, fe.zbuf_w - 1);
      const int zy1 = std::min(zy0 + 1, fe.zbuf_h - 1);
      const uint16_t q00 =
          fe.static_zbuf[static_cast<size_t>(zy0) * static_cast<size_t>(fe.zbuf_w) + size_t(zx0)];
      const uint16_t q10 =
          fe.static_zbuf[static_cast<size_t>(zy0) * static_cast<size_t>(fe.zbuf_w) + size_t(zx1)];
      const uint16_t q01 =
          fe.static_zbuf[static_cast<size_t>(zy1) * static_cast<size_t>(fe.zbuf_w) + size_t(zx0)];
      const uint16_t q11 =
          fe.static_zbuf[static_cast<size_t>(zy1) * static_cast<size_t>(fe.zbuf_w) + size_t(zx1)];
      if (q00 >= kZBufEmpty || q10 >= kZBufEmpty || q01 >= kZBufEmpty || q11 >= kZBufEmpty)
        return false;
      const uint16_t q_min = std::min(std::min(q00, q10), std::min(q01, q11));
      return double(q_min) * kZBufUnitM > pass_thresh;
    };

    std::vector<uint8_t> keep_candidate(candidates.size(), 0);
    ParallelFor(candidates.size(), n_workers, 4, [&](size_t ci) {
      auto& cand = candidates[ci];
      auto& cluster = cand.cluster;
      // Sample up to 64 representative voxels for O(1) per-frame timeline classification.
      const size_t rep_stride = std::max<size_t>(1, (cluster.voxels.size() + 63) / 64);
      std::vector<Eigen::Vector3d> rep_voxels;
      rep_voxels.reserve(64);
      for (size_t vi = 0; vi < cluster.voxels.size(); vi += rep_stride)
        rep_voxels.push_back(cluster.voxels[vi]);

      const bool has_las_span = std::isfinite(cand.min_rel) && std::isfinite(cand.max_rel);
      const double cluster_t_min = has_las_span ? (gps_t0 + cand.min_rel) : 1.0;
      const double cluster_t_max = has_las_span ? (gps_t0 + cand.max_rel) : -1.0;
      const size_t min_vis_clear =
          std::min<size_t>(3, std::max<size_t>(1, (rep_voxels.size() + 1) / 2));
      auto has_exact_las_hit_near = [&](double t, double win) noexcept -> bool {
        if (cand.exact_las_ivs.empty())
          return false;
        const auto it = std::lower_bound(
            cand.exact_las_ivs.begin(), cand.exact_las_ivs.end(), t - win,
            [](const std::pair<double, double>& iv, double val) { return iv.second < val; });
        return it != cand.exact_las_ivs.end() && it->first <= t + win;
      };

      std::vector<double> occ_times;
      std::vector<double> clear_times;
      size_t far_pure_static_frames = 0;
      for (const auto& fe : frames_) {
        const Eigen::Vector3d xc_c = fe.rotation * cluster.center + fe.translation;
        if (xc_c.z() + cluster.radius <= 0.05)
          continue;
        const double d_center = xc_c.norm();
        if (d_center - cluster.radius > kMaxOcclusionRangeM)
          continue;
        const auto& cp = cams_[fe.camera];
        const double f_fe_grid = 0.5 * (cp.fx * cp.sx + cp.fy * cp.sy);
        const double fg_half_span = std::max(2.40, cluster.radius + 1.50);
        size_t n_vis = 0, n_dyn = 0, n_stat = 0, n_passthrough = 0;
        for (const auto& pw : rep_voxels) {
          const Eigen::Vector3d xc = fe.rotation * pw + fe.translation;
          double u = 0.0, v = 0.0;
          if (!ProjectFisheye(xc, cp.fx, cp.fy, cp.cx, cp.cy, cp.k1, cp.k2, cp.k3, cp.k4, u, v))
            continue;
          if (u < 0.0 || v < 0.0 || u >= double(cp.full_w) || v >= double(cp.full_h))
            continue;
          const double d = xc.norm();
          if (IsOccludedByStatic(fe, u, v, d))
            continue;
          uint8_t state = 0;
          if (!fe.tri_mask.empty() && fe.width > 0 && fe.height > 0) {
            const int gx = std::clamp(int(std::floor(u * cp.sx)), 0, fe.width - 1);
            const int gy = std::clamp(int(std::floor(v * cp.sy)), 0, fe.height - 1);
            state = fe.tri_mask[static_cast<size_t>(gy) * static_cast<size_t>(fe.width) +
                                static_cast<size_t>(gx)];
            if (state == 2)
              continue;
            if (state == 1 && IsOccludedByForegroundDynamicSilhouette(
                                  fe.tri_mask.data(), fe.width, fe.height, f_fe_grid, gx, gy, d,
                                  fg_half_span)) {
              continue;
            }
          }
          ++n_vis;
          if (state == 1)
            ++n_dyn;
          else if (state == 0)
            ++n_stat;
          if (passthrough_deeper_in_zbuf(fe, cp, u, v, d))
            ++n_passthrough;
        }
        if (n_vis == 0)
          continue;

        const double t = fe.sort_time;
        bool sync_las_hit = has_exact_las_hit_near(t, kSyncWindowSec);
        if (!sync_las_hit && cand.multi_pass_las_bins != 0ULL && n_passthrough == 0 &&
            has_las_span && t >= cluster_t_min - kSyncWindowSec &&
            t <= cluster_t_max + kSyncWindowSec) {
          const int tbin_lo =
              std::clamp(int(std::floor((t - kSyncWindowSec - t_span_lo) / bin_dt)), 0, 63);
          const int tbin_hi =
              std::clamp(int(std::floor((t + kSyncWindowSec - t_span_lo) / bin_dt)), 0, 63);
          uint64_t sync_bin_mask = 0ULL;
          for (int tb = tbin_lo; tb <= tbin_hi; ++tb)
            sync_bin_mask |= (uint64_t(1) << tb);
          sync_las_hit = ((cand.multi_pass_las_bins & sync_bin_mask) != 0ULL);
        }

        const bool clear_by_passthrough =
            (n_vis >= min_vis_clear) && (n_passthrough * 4 >= n_vis) && (n_dyn * 10 < n_vis) &&
            !sync_las_hit;
        const bool clear_by_close_static =
            (n_vis >= min_vis_clear) && (d_center <= kCloseRangeMaxM + 1.50) &&
            (n_stat * 10 >= n_vis * 7) && (n_dyn * 20 <= n_vis) && !sync_las_hit;

        if (clear_by_passthrough || clear_by_close_static) {
          clear_times.push_back(t);
        } else {
          if (n_vis >= min_vis_clear && n_stat == n_vis && n_dyn == 0 && !sync_las_hit)
            ++far_pure_static_frames;
          const bool occ_by_mask =
              ((n_dyn >= 2) || (rep_voxels.size() <= 2 && n_dyn >= 1)) && (n_dyn * 5 >= n_vis);
          if (occ_by_mask || sync_las_hit)
            occ_times.push_back(t);
        }
      }

      for (const auto& [iv_l, iv_r] : cand.exact_las_ivs) {
        auto not_near_clear = [&](double t_las) {
          const auto it = std::lower_bound(clear_times.begin(), clear_times.end(),
                                           t_las - kSyncWindowSec);
          return it == clear_times.end() || *it > t_las + kSyncWindowSec;
        };
        if (not_near_clear(iv_l))
          occ_times.push_back(iv_l);
        if (iv_r > iv_l && not_near_clear(iv_r))
          occ_times.push_back(iv_r);
      }

      if (occ_times.empty())
        return;
      if (!cand.has_close_dyn && clear_times.empty() &&
          far_pure_static_frames >= std::max<size_t>(6, occ_times.size() * 4)) {
        // Spurious far-only cluster (e.g. elevated roof eave grazed once by foreground mask halo)
        // observed cleanly static across >= 4x more unobstructed views without ever being confirmed
        // dynamic at close range or showing pass-through clearance.
        return;
      }
      std::sort(occ_times.begin(), occ_times.end());
      std::sort(clear_times.begin(), clear_times.end());

      size_t start_i = 0;
      while (start_i < occ_times.size()) {
        double seg_lo = occ_times[start_i];
        double seg_hi = seg_lo;
        size_t end_i = start_i;
        while (end_i + 1 < occ_times.size()) {
          const double next_t = occ_times[end_i + 1];
          if (next_t - seg_hi > kMaxEpisodeBridgeSec)
            break;
          const auto cl_it = std::upper_bound(clear_times.begin(), clear_times.end(), seg_hi);
          if (cl_it != clear_times.end() && *cl_it < next_t)
            break;
          seg_hi = next_t;
          ++end_i;
        }

        const double pad_sec = (seg_hi - seg_lo <= 2.5) ? kTransientPadSec : kEpisodePadSec;
        double iv_lo = seg_lo - pad_sec;
        const auto prev_cl = std::lower_bound(clear_times.begin(), clear_times.end(), seg_lo);
        if (prev_cl != clear_times.begin()) {
          const double tc_prev = *(prev_cl - 1);
          iv_lo = std::max(iv_lo, std::min(seg_lo, tc_prev + std::max(0.25, 0.25 * (seg_lo - tc_prev))));
        }

        double iv_hi = seg_hi + pad_sec;
        const auto next_cl = std::upper_bound(clear_times.begin(), clear_times.end(), seg_hi);
        if (next_cl != clear_times.end()) {
          const double tc_next = *next_cl;
          iv_hi = std::min(iv_hi, std::max(seg_hi, tc_next - std::max(0.25, 0.25 * (tc_next - seg_hi))));
        }

        if (iv_hi >= iv_lo) {
          if (!cluster.active_intervals.empty() &&
              iv_lo <= cluster.active_intervals.back().second) {
            cluster.active_intervals.back().second =
                std::max(cluster.active_intervals.back().second, iv_hi);
          } else {
            cluster.active_intervals.emplace_back(iv_lo, iv_hi);
          }
        }
        start_i = end_i + 1;
      }

      if (!cluster.active_intervals.empty())
        keep_candidate[ci] = 1;
    });

    for (size_t ci = 0; ci < candidates.size(); ++ci) {
      if (keep_candidate[ci])
        dynamic_clusters_.push_back(std::move(candidates[ci].cluster));
    }
  }

  voxel_table_primed_ = true;
}

Image DynamicLasFilter::BuildDynamicOcclusionGrid(uint32_t image_id, const Camera& grid_cam,
                                                  const Pose& pose,
                                                  const Eigen::Vector3d* rs_omega, int rs_axis,
                                                  const Image* static_las_depth,
                                                  const Eigen::Vector3d* rs_moved) const {
  if (!voxel_table_primed_ || !stats_.synced_gps_time || dynamic_clusters_.empty() ||
      image_id >= image_to_frame_.size() || grid_cam.width <= 0 || grid_cam.height <= 0)
    return {};
  const size_t fi = image_to_frame_[image_id];
  if (fi == ~size_t(0) || fi >= frames_.size())
    return {};
  const FrameEntry& fe = frames_[fi];
  const double t_img = fe.sort_time;

  std::vector<const DynamicCluster*> active;
  for (const auto& c : dynamic_clusters_) {
    for (const auto& [lo, hi] : c.active_intervals) {
      if (t_img >= lo && t_img <= hi) {
        active.push_back(&c);
        break;
      }
    }
  }
  if (active.empty())
    return {};

  const int w = grid_cam.width;
  const int h = grid_cam.height;
  const double fx = grid_cam.params[0], fy = grid_cam.params[1];
  const double cx = grid_cam.params[2], cy = grid_cam.params[3];
  const double k1 = grid_cam.params[4], k2 = grid_cam.params[5];
  const double k3 = grid_cam.params[6], k4 = grid_cam.params[7];
  const double f_grid = 0.5 * (fx + fy);
  if (!(f_grid > 0.0))
    return {};

  const Eigen::Matrix3d r_cw = pose.Rotation().toRotationMatrix();
  const Eigen::Vector3d t_cw = pose.Translation();
  const bool has_rs_rot = rs_omega && !rs_omega->isZero();
  const bool has_rs_trans = rs_moved && !rs_moved->isZero();
  const bool has_rs = has_rs_rot || has_rs_trans;
  const int axis_len = rs_axis ? h : w;
  const bool has_las_d =
      static_las_depth && !static_las_depth->Empty() && static_las_depth->type == PixelType::F32 &&
      static_las_depth->channels == 1 && static_las_depth->width == w &&
      static_las_depth->height == h;

  auto min_static_las_3x3 = [&](int gx, int gy) noexcept -> double {
    double best = std::numeric_limits<double>::infinity();
    const int y0 = std::max(0, gy - 1), y1 = std::min(h - 1, gy + 1);
    const int x0 = std::max(0, gx - 1), x1 = std::min(w - 1, gx + 1);
    for (int y = y0; y <= y1; ++y) {
      const float* row = static_las_depth->Row<float>(y);
      for (int x = x0; x <= x1; ++x) {
        const float v = row[x];
        if (std::isfinite(v) && v > 0.f && double(v) < best)
          best = double(v);
      }
    }
    return best;
  };

  auto vetoed_by_sync_frame = [&](const Eigen::Vector3d& pw) noexcept -> bool {
    const Eigen::Vector3d xc_fe = fe.rotation * pw + fe.translation;
    if (!(xc_fe.z() > 0.05))
      return false;
    const auto& cp_fe = cams_[fe.camera];
    double u_fe = 0.0, v_fe = 0.0;
    if (!ProjectFisheye(xc_fe, cp_fe.fx, cp_fe.fy, cp_fe.cx, cp_fe.cy, cp_fe.k1, cp_fe.k2, cp_fe.k3,
                        cp_fe.k4, u_fe, v_fe))
      return false;
    if (u_fe < 0.0 || v_fe < 0.0 || u_fe >= double(cp_fe.full_w) || v_fe >= double(cp_fe.full_h))
      return false;
    const double d_fe = xc_fe.norm();

    // Close-range confident-static 2D veto: within d <= kSegReliableRangeM (5.5 m, where any
    // human subtends 100-600 px), if the 9x9 synchronous mask neighborhood contains zero dynamic
    // detections (every valid cell is confident static state == 0), the voxel lies on an already-
    // vacated walkway rather than a missed far-range (10-16 px) dynamic object.
    if (d_fe <= kSegReliableRangeM && !fe.tri_mask.empty() && fe.width > 0 && fe.height > 0) {
      const int gx_fe = std::clamp(int(std::floor(u_fe * cp_fe.sx)), 0, fe.width - 1);
      const int gy_fe = std::clamp(int(std::floor(v_fe * cp_fe.sy)), 0, fe.height - 1);
      const int my0 = std::max(0, gy_fe - 4), my1 = std::min(fe.height - 1, gy_fe + 4);
      const int mx0 = std::max(0, gx_fe - 4), mx1 = std::min(fe.width - 1, gx_fe + 4);
      bool has_near_dyn = false;
      bool has_valid_stat = false;
      for (int my = my0; my <= my1 && !has_near_dyn; ++my) {
        const size_t r = static_cast<size_t>(my) * static_cast<size_t>(fe.width);
        for (int mx = mx0; mx <= mx1; ++mx) {
          const uint8_t st = fe.tri_mask[r + static_cast<size_t>(mx)];
          if (st == 1) {
            has_near_dyn = true;
            break;
          }
          if (st == 0)
            has_valid_stat = true;
        }
      }
      if (has_valid_stat && !has_near_dyn)
        return true;
    }

    if (fe.static_zbuf.empty() || fe.zbuf_w <= 0 || fe.zbuf_h <= 0)
      return false;
    const int zx = std::clamp(int(std::floor(u_fe * cp_fe.zsx)), 0, fe.zbuf_w - 1);
    const int zy = std::clamp(int(std::floor(v_fe * cp_fe.zsy)), 0, fe.zbuf_h - 1);
    const uint16_t zq_center =
        fe.static_zbuf[static_cast<size_t>(zy) * static_cast<size_t>(fe.zbuf_w) +
                       static_cast<size_t>(zx)];
    // Synchronous LiDAR pass-through veto: if a confident-static laser ray at t_img +/- 0.60 s
    // travelled straight through pw and struck a static surface > 0.35 m behind pw, pw is
    // physically verified empty air at t_img. Beyond 10 m require a unanimous 2x2 deeper block so
    // a single coarse z-buffer cell (12-25 cm wide) grazing beside a limb cannot falsely veto.
    const double pass_thresh = d_fe + std::max(0.35, 0.05 * d_fe);
    if (d_fe <= kCloseRangeMaxM + 1.50) {
      if (zq_center < kZBufEmpty && double(zq_center) * kZBufUnitM > pass_thresh)
        return true;
    } else {
      const double fx_p = u_fe * cp_fe.zsx - 0.5;
      const double fy_p = v_fe * cp_fe.zsy - 0.5;
      const int px0 = std::clamp(int(std::floor(fx_p)), 0, fe.zbuf_w - 1);
      const int py0 = std::clamp(int(std::floor(fy_p)), 0, fe.zbuf_h - 1);
      const int px1 = std::min(px0 + 1, fe.zbuf_w - 1);
      const int py1 = std::min(py0 + 1, fe.zbuf_h - 1);
      const uint16_t p00 =
          fe.static_zbuf[static_cast<size_t>(py0) * static_cast<size_t>(fe.zbuf_w) + size_t(px0)];
      const uint16_t p10 =
          fe.static_zbuf[static_cast<size_t>(py0) * static_cast<size_t>(fe.zbuf_w) + size_t(px1)];
      const uint16_t p01 =
          fe.static_zbuf[static_cast<size_t>(py1) * static_cast<size_t>(fe.zbuf_w) + size_t(px0)];
      const uint16_t p11 =
          fe.static_zbuf[static_cast<size_t>(py1) * static_cast<size_t>(fe.zbuf_w) + size_t(px1)];
      if (p00 < kZBufEmpty && p10 < kZBufEmpty && p01 < kZBufEmpty && p11 < kZBufEmpty) {
        const uint16_t p_min = std::min(std::min(p00, p10), std::min(p01, p11));
        if (double(p_min) * kZBufUnitM > pass_thresh)
          return true;
      }
    }
    if (!has_las_d) {
      if (zq_center >= kZBufEmpty)
        return false;
      const double d_occ = double(zq_center) * kZBufUnitM;
      return d_fe > d_occ + std::max(0.20, 0.03 * d_fe);
    }
    // When high-res static_las_depth is provided, fine silhouette edges (e.g. a pillar 0.8 m in
    // front of a seated person) are resolved per-pixel by min_static_las_3x3; use the gap-sealed
    // 256x256 static_zbuf strictly as a 2x2-unanimous solid-wall X-ray shield so distant clusters
    // behind walls/buildings cannot bleed through >3x3 sparse LiDAR scanline gaps.
    const double fx_z = u_fe * cp_fe.zsx - 0.5;
    const double fy_z = v_fe * cp_fe.zsy - 0.5;
    const int zx0 = std::clamp(int(std::floor(fx_z)), 0, fe.zbuf_w - 1);
    const int zy0 = std::clamp(int(std::floor(fy_z)), 0, fe.zbuf_h - 1);
    const int zx1 = std::min(zx0 + 1, fe.zbuf_w - 1);
    const int zy1 = std::min(zy0 + 1, fe.zbuf_h - 1);
    const uint16_t q00 =
        fe.static_zbuf[static_cast<size_t>(zy0) * static_cast<size_t>(fe.zbuf_w) + size_t(zx0)];
    const uint16_t q10 =
        fe.static_zbuf[static_cast<size_t>(zy0) * static_cast<size_t>(fe.zbuf_w) + size_t(zx1)];
    const uint16_t q01 =
        fe.static_zbuf[static_cast<size_t>(zy1) * static_cast<size_t>(fe.zbuf_w) + size_t(zx0)];
    const uint16_t q11 =
        fe.static_zbuf[static_cast<size_t>(zy1) * static_cast<size_t>(fe.zbuf_w) + size_t(zx1)];
    if (q00 >= kZBufEmpty || q10 >= kZBufEmpty || q01 >= kZBufEmpty || q11 >= kZBufEmpty)
      return false;
    const uint16_t q_max = std::max(std::max(q00, q10), std::max(q01, q11));
    const double d_wall_max = double(q_max) * kZBufUnitM;
    return d_fe > d_wall_max + std::max(0.80, 0.08 * d_fe);
  };

  Image mask;
  for (const DynamicCluster* c : active) {
    const Eigen::Vector3d pc_center = r_cw * c->center + t_cw;
    if (pc_center.z() + c->radius <= 0.05)
      continue;
    if (pc_center.norm() - c->radius > kMaxOcclusionRangeM)
      continue;
    for (const auto& pw : c->voxels) {
      if (vetoed_by_sync_frame(pw))
        continue;
      const Eigen::Vector3d p_ref = r_cw * pw + t_cw;
      Eigen::Vector3d p_cv = p_ref;
      double ug = 0.0, vg = 0.0;
      if (!ProjectFisheye(p_cv, fx, fy, cx, cy, k1, k2, k3, k4, ug, vg))
        continue;
      if (has_rs && axis_len > 0) {
        bool ok = true;
        for (int it = 0; it < 2; ++it) {
          const int line = std::clamp(int(std::floor(rs_axis ? vg : ug)), 0, axis_len - 1);
          const double s = (double(line) + 0.5 - 0.5 * double(axis_len)) / double(axis_len);
          const Eigen::Vector3d shifted = has_rs_trans ? (p_ref - s * (*rs_moved)) : p_ref;
          p_cv = has_rs_rot ? (AxisAngleMatrix(s * (*rs_omega)) * shifted) : shifted;
          if (!ProjectFisheye(p_cv, fx, fy, cx, cy, k1, k2, k3, k4, ug, vg)) {
            ok = false;
            break;
          }
        }
        if (!ok)
          continue;
      }
      const double d_vox = p_cv.norm();
      if (!(d_vox > 0.15) || d_vox > kMaxOcclusionRangeM)
        continue;
      const double r_f = std::clamp((f_grid * (1.25 * kVoxelSizeM)) / d_vox + 1.25, 1.5, 22.0);
      const int r_i = int(std::ceil(r_f));
      if (ug + r_i < 0.0 || vg + r_i < 0.0 || ug - r_i >= double(w) || vg - r_i >= double(h))
        continue;
      const double r2_lim = r_f * r_f;
      const double fg_margin = std::max(0.20, 0.03 * d_vox);
      const int x0 = std::max(0, int(std::floor(ug - r_f)));
      const int x1 = std::min(w - 1, int(std::ceil(ug + r_f)));
      const int y0 = std::max(0, int(std::floor(vg - r_f)));
      const int y1 = std::min(h - 1, int(std::ceil(vg + r_f)));
      for (int gy = y0; gy <= y1; ++gy) {
        const double dy = (double(gy) + 0.5) - vg;
        for (int gx = x0; gx <= x1; ++gx) {
          const double dx = (double(gx) + 0.5) - ug;
          if (dx * dx + dy * dy > r2_lim)
            continue;
          if (has_las_d && min_static_las_3x3(gx, gy) + fg_margin < d_vox)
            continue;
          if (mask.Empty())
            mask = Image::Create(w, h, 1, PixelType::U8, true);
          mask.At<uint8_t>(gy, gx) = 255;
        }
      }
    }
  }
  return mask;
}

void DynamicLasFilter::UpdateStaticZBufFromChunk(const LasHeader& header,
                                                 const std::vector<LasPoint>& chunk,
                                                 int /*workers*/) {
  if (!stats_.synced_gps_time || frame_times_.empty() || chunk.empty())
    return;
  constexpr double kNearR2 = kNearCameraRadiusM * kNearCameraRadiusM;
  for (const auto& pt : chunk) {
    const double tp = pt.gps_time;
    if (!std::isfinite(tp))
      continue;
    const auto lo_it =
        std::lower_bound(frame_times_.begin(), frame_times_.end(), tp - kSyncWindowSec);
    if (lo_it == frame_times_.end() || *lo_it > tp + kSyncWindowSec)
      continue;
    const size_t lo = static_cast<size_t>(lo_it - frame_times_.begin());
    const Eigen::Vector3d world = LasCoordinates(header, pt);
    size_t hi = lo;
    bool near_cam = false;
    while (hi < frames_.size() && frame_times_[hi] <= tp + kSyncWindowSec) {
      if ((world - frames_[hi].center).squaredNorm() < kNearR2) {
        near_cam = true;
        break;
      }
      ++hi;
    }
    if (near_cam)
      continue;
    for (size_t fi = lo; fi < hi; ++fi) {
      auto& fe = frames_[fi];
      if (fe.tri_mask.empty() || fe.zbuf_w <= 0 || fe.zbuf_h <= 0)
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
      const uint8_t state =
          fe.tri_mask[static_cast<size_t>(gy) * static_cast<size_t>(fe.width) +
                      static_cast<size_t>(gx)];
      if (state != 0)
        continue;
      const uint16_t zq = QuantizeDepth4mm(xc.norm());
      if (zq >= kZBufEmpty)
        continue;
      if (fe.static_zbuf.empty())
        fe.static_zbuf.assign(static_cast<size_t>(fe.zbuf_w) * static_cast<size_t>(fe.zbuf_h),
                              kZBufEmpty);
      const int zx = std::clamp(int(std::floor(u * cp.zsx)), 0, fe.zbuf_w - 1);
      const int zy = std::clamp(int(std::floor(v * cp.zsy)), 0, fe.zbuf_h - 1);
      uint16_t& cell =
          fe.static_zbuf[static_cast<size_t>(zy) * static_cast<size_t>(fe.zbuf_w) +
                         static_cast<size_t>(zx)];
      if (zq < cell)
        cell = zq;
    }
  }
}

uint8_t DynamicLasFilter::ClassifyPoint(const LasHeader& header, const std::array<int32_t, 3>& raw,
                                        double tp) const {
  if (!std::isfinite(tp) || frame_times_.empty())
    return 0;
  const bool in_capture_span = (tp >= frame_times_.front() - kSyncWindowSec &&
                                tp <= frame_times_.back() + kSyncWindowSec);
  if (!in_capture_span)
    return 0;

  LasPoint tmp;
  tmp.raw = raw;
  const Eigen::Vector3d world = LasCoordinates(header, tmp);
  constexpr double kNearR2 = kNearCameraRadiusM * kNearCameraRadiusM;

  const auto lo_it =
      std::lower_bound(frame_times_.begin(), frame_times_.end(), tp - kSyncWindowSec);
  if (lo_it != frame_times_.end() && *lo_it <= tp + kSyncWindowSec) {
    const size_t lo = static_cast<size_t>(lo_it - frame_times_.begin());
    size_t hi = lo;
    while (hi < frames_.size() && frame_times_[hi] <= tp + kSyncWindowSec) {
      if ((world - frames_[hi].center).squaredNorm() < kNearR2)
        return 1;
      ++hi;
    }

    double w_dyn = 0.0;
    double w_stat = 0.0;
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
      const double d2 = xc.squaredNorm();
      const double d = std::sqrt(d2);
      if (IsOccludedByStatic(fe, u, v, d))
        continue;
      const int gx = std::clamp(int(std::floor(u * cp.sx)), 0, fe.width - 1);
      const int gy = std::clamp(int(std::floor(v * cp.sy)), 0, fe.height - 1);
      const uint8_t state =
          fe.tri_mask[static_cast<size_t>(gy) * static_cast<size_t>(fe.width) +
                      static_cast<size_t>(gx)];
      const double f_fe_grid = 0.5 * (cp.fx * cp.sx + cp.fy * cp.sy);
      if (state == 1 && IsOccludedByForegroundDynamicSilhouette(
                            fe.tri_mask.data(), fe.width, fe.height, f_fe_grid, gx, gy, d)) {
        continue;
      }
      const double w = 1.0 / std::max(d2, 0.25);
      if (state == 1)
        w_dyn += w;
      else if (state == 0)
        w_stat += w;
      else if (state == 3)
        w_stat += kStaticBorderWeight * w;
    }
    if (w_dyn > kDynDominanceRatio * w_stat)
      return 2;
  }

  if (voxel_table_primed_ && dynamic_voxels_.Contains(PackVoxelKey(world)))
    return 2;

  return 0;
}

void DynamicLasFilter::FilterPackedPointsConst(const LasHeader& header, const void* raw_base,
                                               size_t stride_bytes, double gps_t0,
                                               const float* gps_rel, size_t count,
                                               std::vector<uint8_t>& out_drop, uint64_t& out_near,
                                               uint64_t& out_sync, int workers) const {
  out_drop.assign(count, 0);
  out_near = 0;
  out_sync = 0;
  if (count == 0 || !stats_.synced_gps_time || frames_.empty() || !raw_base || !gps_rel ||
      stride_bytes < sizeof(std::array<int32_t, 3>))
    return;

  const int n_workers =
      workers > 0 ? workers : std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  std::atomic<uint64_t> near_culled{0};
  std::atomic<uint64_t> sync_culled{0};
  const auto* base = static_cast<const uint8_t*>(raw_base);

  ParallelFor(count, n_workers, 4096, [&](size_t i) {
    const float rel = gps_rel[i];
    if (!std::isfinite(rel))
      return;
    std::array<int32_t, 3> raw{};
    std::memcpy(raw.data(), base + i * stride_bytes, sizeof(raw));
    const uint8_t r = ClassifyPoint(header, raw, gps_t0 + double(rel));
    if (r == 0)
      return;
    out_drop[i] = 1;
    if (r == 1)
      near_culled.fetch_add(1, std::memory_order_relaxed);
    else
      sync_culled.fetch_add(1, std::memory_order_relaxed);
  });

  out_near = near_culled.load(std::memory_order_relaxed);
  out_sync = sync_culled.load(std::memory_order_relaxed);
}

void DynamicLasFilter::FilterRawPointsFromRelIntervals(const LasHeader& header, const void* raw_base,
                                                       size_t stride_bytes, double gps_t0,
                                                       const Vec2f* gps_intervals, size_t count,
                                                       std::vector<uint8_t>& out_drop,
                                                       uint64_t& out_near, uint64_t& out_sync,
                                                       int workers) const {
  out_drop.assign(count, 0);
  out_near = 0;
  out_sync = 0;
  if (count == 0 || !stats_.synced_gps_time || frames_.empty() || !raw_base || !gps_intervals ||
      stride_bytes < sizeof(std::array<int32_t, 3>))
    return;

  const int n_workers =
      workers > 0 ? workers : std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  std::atomic<uint64_t> near_culled{0};
  std::atomic<uint64_t> sync_culled{0};
  const auto* base = static_cast<const uint8_t*>(raw_base);

  ParallelFor(count, n_workers, 4096, [&](size_t i) {
    const float t0 = gps_intervals[i].x;
    if (!std::isfinite(t0))
      return;
    std::array<int32_t, 3> raw{};
    std::memcpy(raw.data(), base + i * stride_bytes, sizeof(raw));
    const uint8_t r0 = ClassifyPoint(header, raw, gps_t0 + double(t0));
    if (r0 == 0)
      return;  // Confirmed static (or outside exposure span) at min_t -> keep.
    const float t1 = gps_intervals[i].y;
    uint8_t reason = r0;
    if (std::isfinite(t1) && t1 != t0) {
      const uint8_t r1 = ClassifyPoint(header, raw, gps_t0 + double(t1));
      if (r1 == 0)
        return;  // Multi-pass static surface confirmed clear at max_t -> keep.
      if (r1 == 1)
        reason = 1;
    }
    out_drop[i] = 1;
    if (reason == 1)
      near_culled.fetch_add(1, std::memory_order_relaxed);
    else
      sync_culled.fetch_add(1, std::memory_order_relaxed);
  });

  out_near = near_culled.load(std::memory_order_relaxed);
  out_sync = sync_culled.load(std::memory_order_relaxed);
}

void DynamicLasFilter::FilterPointsConst(const LasHeader& header,
                                         const std::vector<LasPoint>& chunk,
                                         std::vector<uint8_t>& out_drop, uint64_t& out_near,
                                         uint64_t& out_sync, int workers) const {
  out_drop.assign(chunk.size(), 0);
  out_near = 0;
  out_sync = 0;
  if (chunk.empty() || !stats_.synced_gps_time || frames_.empty())
    return;

  const int n_workers =
      workers > 0 ? workers : std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  std::atomic<uint64_t> near_culled{0};
  std::atomic<uint64_t> sync_culled{0};

  ParallelFor(chunk.size(), n_workers, 4096, [&](size_t i) {
    const uint8_t r = ClassifyPoint(header, chunk[i].raw, chunk[i].gps_time);
    if (r == 0)
      return;
    out_drop[i] = 1;
    if (r == 1)
      near_culled.fetch_add(1, std::memory_order_relaxed);
    else
      sync_culled.fetch_add(1, std::memory_order_relaxed);
  });

  out_near = near_culled.load(std::memory_order_relaxed);
  out_sync = sync_culled.load(std::memory_order_relaxed);
}

void DynamicLasFilter::AccumulateStats(uint64_t tested, uint64_t near_culled,
                                       uint64_t sync_culled) {
  stats_.total_tested += tested;
  stats_.culled_near_camera += near_culled;
  stats_.culled_sync_mask += sync_culled;
}

void DynamicLasFilter::FilterChunk(const LasHeader& header, const std::vector<LasPoint>& chunk,
                                   std::vector<uint8_t>& out_drop, int workers) {
  if (chunk.empty()) {
    out_drop.clear();
    return;
  }
  if (!clock_checked_)
    DetectClockMode(header, chunk);
  if (!voxel_table_primed_ && stats_.synced_gps_time)
    UpdateStaticZBufFromChunk(header, chunk, workers);
  uint64_t near_c = 0;
  uint64_t sync_c = 0;
  FilterPointsConst(header, chunk, out_drop, near_c, sync_c, workers);
  AccumulateStats(uint64_t(chunk.size()), near_c, sync_c);
}

DynamicLasFilterStats DynamicLasFilter::Stats() const { return stats_; }

}  // namespace geosun
