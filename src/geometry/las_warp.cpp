#include "geometry/las_warp.h"
#include "io/las.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <nanoflann.hpp>
#include <numeric>
#include <thread>
#include <unordered_set>

namespace geosun {
namespace {
constexpr double kAdjustedGpsEpochShift = 1e9;
constexpr double kMinClockOverlapFraction = 0.10;
constexpr double kClockSpanPaddingSec = 1.0;
constexpr size_t kMinFrames = 20;
constexpr size_t kMinEvalPlanarPoints = 50;
constexpr size_t kMaxEvalSfmPoints = 4000;
constexpr double kEvalVoxelM = 0.03;
constexpr double kEvalMaxNnDistM = 0.50;
constexpr double kEvalMaxPlanarity = 0.04;
constexpr size_t kEvalKnn = 12;
constexpr int32_t kMaxDenseGridCells = 65536;

template <typename T>
T ReadLe(const uint8_t* data, size_t offset) noexcept {
  T value{};
  std::memcpy(&value, data + offset, sizeof(T));
  return value;
}

int32_t ClampRawCoord(double value) noexcept {
  constexpr double lo = double(std::numeric_limits<int32_t>::lowest());
  constexpr double hi = double(std::numeric_limits<int32_t>::max());
  if (!std::isfinite(value))
    return value < 0 ? std::numeric_limits<int32_t>::lowest()
                     : std::numeric_limits<int32_t>::max();
  return int32_t(std::clamp(value, lo, hi));
}

struct VoxelKey {
  int32_t x, y, z;
  bool operator==(const VoxelKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};
struct VoxelKeyHash {
  size_t operator()(const VoxelKey& k) const noexcept {
    uint64_t h = uint64_t(uint32_t(k.x)) * 73856093ULL ^
                 uint64_t(uint32_t(k.y)) * 19349663ULL ^
                 uint64_t(uint32_t(k.z)) * 83492791ULL;
    return size_t(h ^ (h >> 33));
  }
};

struct EvalCloud {
  const std::vector<Eigen::Vector3d>* points = nullptr;
  size_t kdtree_get_point_count() const { return points->size(); }
  double kdtree_get_pt(size_t i, size_t axis) const { return (*points)[i][int(axis)]; }
  template <class Box>
  bool kdtree_get_bbox(Box&) const {
    return false;
  }
};
using EvalTree =
    nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<double, EvalCloud>, EvalCloud,
                                        3, size_t>;

struct EvalMetrics {
  size_t planar_valid = 0;
  double p2p_med = 0.0;
  double p2p_p90 = 0.0;
  double nn_p90 = 0.0;
};

EvalMetrics EvaluateSfMToCloud(const std::vector<Eigen::Vector3d>& las_points,
                               const std::vector<Eigen::Vector3d>& sfm_points) {
  EvalMetrics out;
  if (las_points.size() < kEvalKnn || sfm_points.empty())
    return out;

  // Voxel-downsample LAS sample to 3 cm so 12-NN PCA measures surface planarity rather than
  // single-scanline density clustering.
  std::vector<Eigen::Vector3d> voxelized;
  voxelized.reserve(std::min<size_t>(las_points.size(), 500000));
  std::unordered_set<VoxelKey, VoxelKeyHash> seen;
  seen.reserve(std::min<size_t>(las_points.size(), 500000));
  const double inv_v = 1.0 / kEvalVoxelM;
  for (const auto& p : las_points) {
    const VoxelKey k{int32_t(std::floor(p.x() * inv_v)), int32_t(std::floor(p.y() * inv_v)),
                     int32_t(std::floor(p.z() * inv_v))};
    if (seen.insert(k).second)
      voxelized.push_back(p);
  }
  if (voxelized.size() < kEvalKnn)
    return out;

  EvalCloud cloud{&voxelized};
  EvalTree tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(16));
  tree.buildIndex();

  std::vector<double> d_p2p(sfm_points.size(), std::numeric_limits<double>::quiet_NaN());
  std::vector<double> d_nn(sfm_points.size(), std::numeric_limits<double>::quiet_NaN());
  const double max_d2 = kEvalMaxNnDistM * kEvalMaxNnDistM;
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  ParallelFor(sfm_points.size(), workers, 128, [&](size_t qi) {
    const auto& q = sfm_points[qi];
    std::array<size_t, kEvalKnn> idx{};
    std::array<double, kEvalKnn> dist2{};
    const size_t found = tree.knnSearch(q.data(), kEvalKnn, idx.data(), dist2.data());
    if (found < kEvalKnn || dist2[0] > max_d2)
      return;
    d_nn[qi] = std::sqrt(dist2[0]);
    Eigen::Vector3d cen = Eigen::Vector3d::Zero();
    for (size_t k = 0; k < kEvalKnn; ++k)
      cen += voxelized[idx[k]];
    cen /= double(kEvalKnn);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (size_t k = 0; k < kEvalKnn; ++k) {
      const Eigen::Vector3d r = voxelized[idx[k]] - cen;
      cov.noalias() += r * r.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    if (eig.info() != Eigen::Success)
      return;
    const auto vals = eig.eigenvalues();
    const double sum = vals.x() + vals.y() + vals.z();
    if (sum <= 1e-12 || vals.x() / sum >= kEvalMaxPlanarity)
      return;
    const Eigen::Vector3d normal = eig.eigenvectors().col(0);
    d_p2p[qi] = std::abs((q - cen).dot(normal));
  });

  std::vector<double> valid_p2p, valid_nn;
  valid_p2p.reserve(sfm_points.size());
  valid_nn.reserve(sfm_points.size());
  for (size_t i = 0; i < sfm_points.size(); ++i) {
    if (std::isfinite(d_nn[i]))
      valid_nn.push_back(d_nn[i]);
    if (std::isfinite(d_p2p[i]))
      valid_p2p.push_back(d_p2p[i]);
  }
  out.planar_valid = valid_p2p.size();
  out.p2p_med = valid_p2p.empty() ? 0.0 : Quantile(valid_p2p, 0.50);
  out.p2p_p90 = valid_p2p.empty() ? 0.0 : Quantile(std::move(valid_p2p), 0.90);
  out.nn_p90 = valid_nn.empty() ? 0.0 : Quantile(std::move(valid_nn), 0.90);
  return out;
}

bool SampleLasWindowed(const fs::path& las_path, const LasHeader& header,
                       const Eigen::Vector3d& box_lo, const Eigen::Vector3d& box_hi,
                       std::vector<Eigen::Vector3d>& out_xyz, std::vector<double>& out_time) {
  out_xyz.clear();
  out_time.clear();
  if (header.count == 0 || (header.format != 1 && header.format != 3))
    return false;
  std::ifstream stream(las_path, std::ios::binary);
  if (!stream)
    return false;

  constexpr uint64_t kMaxWindows = 128;
  constexpr uint64_t kMaxWindowRecords = 32768;
  const uint64_t num_windows =
      std::min<uint64_t>(kMaxWindows, std::max<uint64_t>(1, header.count / 4096));
  const uint64_t win_records =
      std::min<uint64_t>(kMaxWindowRecords, (header.count + num_windows - 1) / num_windows);
  std::vector<uint8_t> bytes(size_t(win_records * header.record_size));
  out_xyz.reserve(size_t(num_windows * win_records / 2));
  out_time.reserve(size_t(num_windows * win_records / 2));

  for (uint64_t w = 0; w < num_windows; ++w) {
    const uint64_t start =
        num_windows > 1 ? (w * (header.count - win_records)) / (num_windows - 1) : 0;
    const uint64_t count = std::min<uint64_t>(win_records, header.count - start);
    const uint64_t byte_off = uint64_t(header.offset) + start * uint64_t(header.record_size);
    stream.seekg(std::streamoff(byte_off), std::ios::beg);
    const size_t nbytes = size_t(count * header.record_size);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(nbytes)))
      return false;
    for (uint64_t i = 0; i < count; ++i) {
      const uint8_t* p = bytes.data() + i * header.record_size;
      LasPoint pt;
      pt.raw[0] = ReadLe<int32_t>(p, 0);
      pt.raw[1] = ReadLe<int32_t>(p, 4);
      pt.raw[2] = ReadLe<int32_t>(p, 8);
      pt.classification = p[15];
      if (!KeepLasPoint(pt))
        continue;
      pt.gps_time = ReadLe<double>(p, 20);
      if (!std::isfinite(pt.gps_time))
        continue;
      const Eigen::Vector3d world = LasCoordinates(header, pt);
      if ((world.array() < box_lo.array()).any() || (world.array() > box_hi.array()).any())
        continue;
      out_xyz.push_back(world);
      out_time.push_back(pt.gps_time);
    }
  }
  return !out_xyz.empty();
}

bool DetectClockModeForFrames(const std::vector<double>& sample_times,
                              std::vector<LasDriftWarp::FrameAnchor>& frames,
                              std::string& out_mode) {
  if (sample_times.empty() || frames.empty()) {
    out_mode = "none";
    return false;
  }
  double w_lo = std::numeric_limits<double>::infinity(),
         w_hi = -std::numeric_limits<double>::infinity();
  double f_lo = std::numeric_limits<double>::infinity(),
         f_hi = -std::numeric_limits<double>::infinity();
  for (const auto& f : frames) {
    w_lo = std::min(w_lo, f.week_sec);
    w_hi = std::max(w_hi, f.week_sec);
    f_lo = std::min(f_lo, f.full_gps);
    f_hi = std::max(f_hi, f.full_gps);
  }
  struct ModeRange {
    const char* name;
    double lo;
    double hi;
    size_t hits;
  };
  std::array<ModeRange, 3> modes{{
      {"week_seconds", w_lo - kClockSpanPaddingSec, w_hi + kClockSpanPaddingSec, 0},
      {"adjusted_gps", f_lo - kAdjustedGpsEpochShift - kClockSpanPaddingSec,
       f_hi - kAdjustedGpsEpochShift + kClockSpanPaddingSec, 0},
      {"full_gps", f_lo - kClockSpanPaddingSec, f_hi + kClockSpanPaddingSec, 0},
  }};
  const size_t stride = std::max<size_t>(1, sample_times.size() / 16384);
  size_t tested = 0;
  for (size_t i = 0; i < sample_times.size(); i += stride) {
    const double t = sample_times[i];
    if (!std::isfinite(t))
      continue;
    ++tested;
    for (auto& m : modes)
      if (t >= m.lo && t <= m.hi)
        ++m.hits;
  }
  if (tested == 0) {
    out_mode = "none";
    return false;
  }
  size_t best = 0;
  for (size_t k = 1; k < modes.size(); ++k)
    if (modes[k].hits > modes[best].hits)
      best = k;
  const double overlap = double(modes[best].hits) / double(tested);
  if (overlap < kMinClockOverlapFraction) {
    out_mode = "unsynced";
    return false;
  }
  out_mode = modes[best].name;
  for (auto& f : frames) {
    if (best == 0)
      f.sort_time = f.week_sec;
    else if (best == 1)
      f.sort_time = f.full_gps - kAdjustedGpsEpochShift;
    else
      f.sort_time = f.full_gps;
  }
  return true;
}
}  // namespace

Json LasDriftWarpStats::ToJson() const {
  return {{"version", LasDriftWarp::kVersion},
          {"enabled", enabled},
          {"active", active},
          {"reason", reason},
          {"clock_mode", clock_mode},
          {"rig_frames", rig_frames},
          {"spatial_anchors", spatial_anchors},
          {"smooth_drift_med_m", smooth_drift_med_m},
          {"smooth_drift_p90_m", smooth_drift_p90_m},
          {"smooth_drift_max_m", smooth_drift_max_m},
          {"eval_sfm_points", eval_sfm_points},
          {"planar_valid_before", planar_valid_before},
          {"planar_valid_after", planar_valid_after},
          {"p2p_med_before_m", p2p_med_before_m},
          {"p2p_med_after_m", p2p_med_after_m},
          {"p2p_p90_before_m", p2p_p90_before_m},
          {"p2p_p90_after_m", p2p_p90_after_m},
          {"nn_p90_before_m", nn_p90_before_m},
          {"nn_p90_after_m", nn_p90_after_m},
          {"seconds", seconds}};
}

void LasDriftWarp::SmoothAndIndex(std::vector<FrameAnchor>& frames) {
  std::sort(frames.begin(), frames.end(),
            [](const FrameAnchor& a, const FrameAnchor& b) { return a.sort_time < b.sort_time; });
  const size_t n = frames.size();
  std::vector<Eigen::Vector3d> smooth(n, Eigen::Vector3d::Zero());
  std::vector<double> huber_w(n, 1.0);
  const double inv_2st2 = 0.5 / (kTemporalSigmaS * kTemporalSigmaS);
  for (int iter = 0; iter < 5; ++iter) {
    for (size_t i = 0; i < n; ++i) {
      Eigen::Vector3d num = Eigen::Vector3d::Zero();
      double den = 0.0;
      const double ti = frames[i].sort_time;
      for (size_t j = 0; j < n; ++j) {
        const double dt = ti - frames[j].sort_time;
        if (std::abs(dt) > 5.0 * kTemporalSigmaS)
          continue;
        const double w = std::exp(-dt * dt * inv_2st2) * huber_w[j];
        num.noalias() += w * frames[j].drift;
        den += w;
      }
      smooth[i] = den > 1e-12 ? (num / den) : frames[i].drift;
    }
    for (size_t i = 0; i < n; ++i) {
      const double err = (frames[i].drift - smooth[i]).norm();
      huber_w[i] = std::min(1.0, kTemporalHuberM / std::max(err, 1e-6));
    }
  }

  std::vector<double> norms;
  norms.reserve(n);
  frame_times_.resize(n);
  frame_nav_centers_.resize(n);
  for (size_t i = 0; i < n; ++i) {
    frames[i].drift = smooth[i];
    frame_times_[i] = frames[i].sort_time;
    frame_nav_centers_[i] = frames[i].nav_center;
    norms.push_back(smooth[i].norm());
  }
  stats_.rig_frames = n;
  stats_.smooth_drift_med_m = Quantile(norms, 0.50);
  stats_.smooth_drift_p90_m = Quantile(norms, 0.90);
  stats_.smooth_drift_max_m = *std::max_element(norms.begin(), norms.end());

  // Arc-length decimation prevents stationary dwell periods from biasing RBF weights.
  anchors_.clear();
  anchors_.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const bool keep = anchors_.empty() || i + 1 == n ||
                      (frames[i].nav_center - anchors_.back().nav_center).norm() >= kAnchorMinSpacingM ||
                      (frames[i].drift - anchors_.back().drift).norm() >= kAnchorMinDriftDeltaM;
    if (keep)
      anchors_.push_back({frames[i].nav_center, frames[i].drift});
  }
  stats_.spatial_anchors = anchors_.size();
  all_anchor_indices_.resize(anchors_.size());
  std::iota(all_anchor_indices_.begin(), all_anchor_indices_.end(), uint32_t(0));

  // Build pre-merged 27-neighbor dense lookup grid so each LAS point gets O(1) cell lookup.
  use_dense_grid_ = false;
  dense_cells_.clear();
  merged_indices_.clear();
  if (anchors_.empty())
    return;
  Eigen::Vector3d lo = anchors_[0].nav_center, hi = anchors_[0].nav_center;
  for (const auto& a : anchors_) {
    lo = lo.cwiseMin(a.nav_center);
    hi = hi.cwiseMax(a.nav_center);
  }
  const double inv_cell = 1.0 / kGridCellM;
  gx0_ = int32_t(std::floor(lo.x() * inv_cell)) - 1;
  gy0_ = int32_t(std::floor(lo.y() * inv_cell)) - 1;
  gz0_ = int32_t(std::floor(lo.z() * inv_cell)) - 1;
  const int32_t gx1 = int32_t(std::floor(hi.x() * inv_cell)) + 1;
  const int32_t gy1 = int32_t(std::floor(hi.y() * inv_cell)) + 1;
  const int32_t gz1 = int32_t(std::floor(hi.z() * inv_cell)) + 1;
  const int64_t nx64 = int64_t(gx1) - int64_t(gx0_) + 1;
  const int64_t ny64 = int64_t(gy1) - int64_t(gy0_) + 1;
  const int64_t nz64 = int64_t(gz1) - int64_t(gz0_) + 1;
  if (nx64 <= 0 || ny64 <= 0 || nz64 <= 0 || nx64 * ny64 * nz64 > kMaxDenseGridCells)
    return;

  nx_ = int32_t(nx64);
  ny_ = int32_t(ny64);
  nz_ = int32_t(nz64);
  const size_t total_cells = size_t(nx_) * size_t(ny_) * size_t(nz_);
  std::vector<std::vector<uint32_t>> raw_cells(total_cells);
  auto cell_index = [&](int32_t gx, int32_t gy, int32_t gz) -> size_t {
    return (size_t(gz - gz0_) * size_t(ny_) + size_t(gy - gy0_)) * size_t(nx_) + size_t(gx - gx0_);
  };
  for (uint32_t i = 0; i < anchors_.size(); ++i) {
    const auto& c = anchors_[i].nav_center;
    const int32_t gx = int32_t(std::floor(c.x() * inv_cell));
    const int32_t gy = int32_t(std::floor(c.y() * inv_cell));
    const int32_t gz = int32_t(std::floor(c.z() * inv_cell));
    raw_cells[cell_index(gx, gy, gz)].push_back(i);
  }
  dense_cells_.resize(total_cells);
  for (int32_t gz = gz0_; gz <= gz1; ++gz) {
    for (int32_t gy = gy0_; gy <= gy1; ++gy) {
      for (int32_t gx = gx0_; gx <= gx1; ++gx) {
        const size_t ci = cell_index(gx, gy, gz);
        const uint32_t off = uint32_t(merged_indices_.size());
        for (int32_t dz = -1; dz <= 1; ++dz) {
          if (gz + dz < gz0_ || gz + dz > gz1)
            continue;
          for (int32_t dy = -1; dy <= 1; ++dy) {
            if (gy + dy < gy0_ || gy + dy > gy1)
              continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
              if (gx + dx < gx0_ || gx + dx > gx1)
                continue;
              const auto& src = raw_cells[cell_index(gx + dx, gy + dy, gz + dz)];
              merged_indices_.insert(merged_indices_.end(), src.begin(), src.end());
            }
          }
        }
        dense_cells_[ci] = {off, uint32_t(merged_indices_.size() - off)};
      }
    }
  }
  use_dense_grid_ = true;
}

Eigen::Vector3d LasDriftWarp::InterpolateScannerNav(double gps_time) const noexcept {
  if (frame_times_.empty())
    return Eigen::Vector3d::Zero();
  if (gps_time <= frame_times_.front())
    return frame_nav_centers_.front();
  if (gps_time >= frame_times_.back())
    return frame_nav_centers_.back();
  const auto it = std::lower_bound(frame_times_.begin(), frame_times_.end(), gps_time);
  const size_t hi = size_t(it - frame_times_.begin());
  if (hi == 0)
    return frame_nav_centers_.front();
  const size_t lo = hi - 1;
  const double dt = frame_times_[hi] - frame_times_[lo];
  const double alpha = dt > 1e-12 ? std::clamp((gps_time - frame_times_[lo]) / dt, 0.0, 1.0) : 0.0;
  return (1.0 - alpha) * frame_nav_centers_[lo] + alpha * frame_nav_centers_[hi];
}

bool LasDriftWarp::EvaluateAnchorSlice(const Eigen::Vector3d& p, const Eigen::Vector3d& u_hat,
                                       bool has_u, const uint32_t* indices, size_t count,
                                       Eigen::Vector3d& out_gated, Eigen::Vector3d& out_iso,
                                       double* out_d2_pos, double* out_d2_all) const noexcept {
  if (count == 0)
    return false;
  double d2_min_all = std::numeric_limits<double>::infinity();
  double d2_min_pos = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < count; ++i) {
    const auto& a = anchors_[indices[i]];
    const Eigen::Vector3d diff = a.nav_center - p;
    const double d2 = diff.squaredNorm();
    if (d2 < d2_min_all)
      d2_min_all = d2;
    if (has_u && diff.dot(u_hat) > 0.0 && d2 < d2_min_pos)
      d2_min_pos = d2;
  }

  const double inv_2s2 = 0.5 / (kSpatialSigmaM * kSpatialSigmaM);
  const double inv_ramp = 1.0 / kHalfSpaceRampM;
  const bool any_pos = has_u && std::isfinite(d2_min_pos);

  Eigen::Vector3d disp_gated = Eigen::Vector3d::Zero();
  double w_gated_sum = 0.0;
  Eigen::Vector3d disp_iso = Eigen::Vector3d::Zero();
  double w_iso_sum = 0.0;

  for (size_t i = 0; i < count; ++i) {
    const auto& a = anchors_[indices[i]];
    const Eigen::Vector3d diff = a.nav_center - p;
    const double d2 = diff.squaredNorm();
    if (any_pos) {
      const double dot = diff.dot(u_hat);
      if (dot > 0.0) {
        const double gate = std::min(1.0, dot * inv_ramp);
        const double w = std::exp(-(d2 - d2_min_pos) * inv_2s2) * gate;
        disp_gated.noalias() += w * a.drift;
        w_gated_sum += w;
      }
    }
    const double w_iso = std::exp(-(d2 - d2_min_all) * inv_2s2);
    disp_iso.noalias() += w_iso * a.drift;
    w_iso_sum += w_iso;
  }

  out_iso = w_iso_sum > 1e-12 ? Eigen::Vector3d(disp_iso / w_iso_sum) : Eigen::Vector3d::Zero();
  if (out_d2_pos)
    *out_d2_pos = d2_min_pos;
  if (out_d2_all)
    *out_d2_all = d2_min_all;
  if (w_gated_sum >= 1e-6) {
    out_gated = disp_gated / w_gated_sum;
    return true;
  }
  return false;
}

Eigen::Vector3d LasDriftWarp::Displacement(const Eigen::Vector3d& world_point,
                                           double gps_time) const noexcept {
  if (anchors_.empty())
    return Eigen::Vector3d::Zero();
  bool has_u = false;
  Eigen::Vector3d u_hat = Eigen::Vector3d::Zero();
  if (std::isfinite(gps_time) && !frame_times_.empty()) {
    const Eigen::Vector3d ray = InterpolateScannerNav(gps_time) - world_point;
    const double nrm = ray.norm();
    if (nrm > 1e-4) {
      u_hat = ray / nrm;
      has_u = true;
    }
  }

  Eigen::Vector3d disp_gated = Eigen::Vector3d::Zero(), disp_iso = Eigen::Vector3d::Zero();
  if (use_dense_grid_) {
    const double inv_cell = 1.0 / kGridCellM;
    const int32_t gx = int32_t(std::floor(world_point.x() * inv_cell));
    const int32_t gy = int32_t(std::floor(world_point.y() * inv_cell));
    const int32_t gz = int32_t(std::floor(world_point.z() * inv_cell));
    if (gx >= gx0_ && gx < gx0_ + nx_ && gy >= gy0_ && gy < gy0_ + ny_ && gz >= gz0_ &&
        gz < gz0_ + nz_) {
      const size_t ci =
          (size_t(gz - gz0_) * size_t(ny_) + size_t(gy - gy0_)) * size_t(nx_) + size_t(gx - gx0_);
      const auto span = dense_cells_[ci];
      if (span.count > 0) {
        double d2_pos = std::numeric_limits<double>::infinity();
        double d2_all = std::numeric_limits<double>::infinity();
        // The 27-neighbor dense grid covers all anchors within kGridCellM (8 m) of any point in
        // the center cell. Requiring d_min <= 4 m (d2 <= 16) guarantees any omitted anchor outside
        // the 27-neighbor box has relative Gaussian weight <= exp(-(64 - 16) / (2*2^2)) = exp(-6)
        // (~0.0025), eliminating cell-boundary discontinuities from Gaussian tails.
        constexpr double kCellTailSafeR2 = 16.0;
        const bool gated_ok = EvaluateAnchorSlice(world_point, u_hat, has_u,
                                                  merged_indices_.data() + span.offset, span.count,
                                                  disp_gated, disp_iso, &d2_pos, &d2_all);
        if (gated_ok && d2_pos <= kCellTailSafeR2)
          return disp_gated;
        if (!has_u && d2_all <= kCellTailSafeR2)
          return disp_iso;
      }
    }
  }

  if (EvaluateAnchorSlice(world_point, u_hat, has_u, all_anchor_indices_.data(),
                          all_anchor_indices_.size(), disp_gated, disp_iso)) {
    return disp_gated;
  }
  return disp_iso;
}

void LasDriftWarp::WarpChunkToRaw(const LasHeader& header, std::vector<LasPoint>& chunk,
                                  int workers) const {
  if (!stats_.active || chunk.empty())
    return;
  const int n_workers =
      workers > 0 ? workers : std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  const Eigen::Quaterniond inv_rot = header.converted ? header.frame.rotation.conjugate()
                                                      : Eigen::Quaterniond::Identity();
  const double inv_scale = header.converted ? (1.0 / header.frame.scale) : 1.0;
  const Eigen::Vector3d inv_las_scale = header.scale.cwiseInverse();

  ParallelFor(chunk.size(), n_workers, 4096, [&](size_t i) {
    auto& pt = chunk[i];
    const Eigen::Vector3d world = LasCoordinates(header, pt);
    const Eigen::Vector3d warped = world + Displacement(world, pt.gps_time);
    Eigen::Vector3d file_pt = warped;
    if (header.converted)
      file_pt = (inv_rot * (warped - header.frame.translation)) * inv_scale;
    const Eigen::Vector3d raw_f = (file_pt - header.origin).cwiseProduct(inv_las_scale);
    pt.raw[0] = ClampRawCoord(std::round(raw_f.x()));
    pt.raw[1] = ClampRawCoord(std::round(raw_f.y()));
    pt.raw[2] = ClampRawCoord(std::round(raw_f.z()));
  });
}

LasDriftWarp LasDriftWarp::BuildFromAnchors(std::vector<FrameAnchor> frames,
                                            const std::vector<Eigen::Vector3d>* sample_las_world,
                                            const std::vector<double>* sample_las_time,
                                            const std::vector<Eigen::Vector3d>* eval_sfm_points,
                                            const std::string& clock_mode) {
  const auto started = Clock::now();
  LasDriftWarp warp;
  warp.stats_.enabled = true;
  warp.stats_.clock_mode = clock_mode;
  if (frames.size() < kMinFrames) {
    warp.stats_.reason = "too_few_frames";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  warp.SmoothAndIndex(frames);

  if (warp.stats_.smooth_drift_med_m > kMaxSaneMedDriftM) {
    warp.stats_.reason = "excessive_median_drift";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }
  if (warp.stats_.smooth_drift_p90_m < kTriggerP90M &&
      warp.stats_.smooth_drift_max_m < kTriggerMaxM) {
    warp.stats_.reason = "below_drift_threshold";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  if (!sample_las_world || !sample_las_time || !eval_sfm_points ||
      sample_las_world->size() != sample_las_time->size()) {
    warp.stats_.active = true;
    warp.stats_.reason = "active_unvalidated";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  warp.stats_.eval_sfm_points = eval_sfm_points->size();
  const EvalMetrics before = EvaluateSfMToCloud(*sample_las_world, *eval_sfm_points);
  warp.stats_.planar_valid_before = before.planar_valid;
  warp.stats_.p2p_med_before_m = before.p2p_med;
  warp.stats_.p2p_p90_before_m = before.p2p_p90;
  warp.stats_.nn_p90_before_m = before.nn_p90;
  if (before.planar_valid < kMinEvalPlanarPoints) {
    warp.stats_.reason = "too_few_eval_points";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  std::vector<Eigen::Vector3d> warped_sample(sample_las_world->size());
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  ParallelFor(sample_las_world->size(), workers, 4096, [&](size_t i) {
    warped_sample[i] =
        (*sample_las_world)[i] + warp.Displacement((*sample_las_world)[i], (*sample_las_time)[i]);
  });

  const EvalMetrics after = EvaluateSfMToCloud(warped_sample, *eval_sfm_points);
  warp.stats_.planar_valid_after = after.planar_valid;
  warp.stats_.p2p_med_after_m = after.p2p_med;
  warp.stats_.p2p_p90_after_m = after.p2p_p90;
  warp.stats_.nn_p90_after_m = after.nn_p90;

  const bool no_smearing =
      double(after.planar_valid) >= kMinPlanarRetention * double(before.planar_valid);
  const bool no_med_regress = after.p2p_med <= before.p2p_med + kMaxMedRegressM;
  const bool no_p90_regress = after.p2p_p90 <= before.p2p_p90 && after.nn_p90 <= before.nn_p90;
  const bool gained_p90 = after.p2p_p90 <= before.p2p_p90 * (1.0 - kMinP90GainRatio) ||
                          after.nn_p90 <= before.nn_p90 * (1.0 - kMinP90GainRatio);

  if (!no_smearing) {
    warp.stats_.reason = "planar_retention_failed";
  } else if (!no_med_regress) {
    warp.stats_.reason = "median_regressed";
  } else if (!no_p90_regress) {
    warp.stats_.reason = "p90_regressed";
  } else if (!gained_p90) {
    warp.stats_.reason = "p90_gain_insufficient";
  } else {
    warp.stats_.active = true;
    warp.stats_.reason = "active";
  }
  warp.stats_.seconds = Seconds(started);
  return warp;
}

LasDriftWarp LasDriftWarp::Build(const Scene& scene, const Reconstruction& uncropped_model,
                                 const LasHeader& header, double time_offset_s) {
  const auto started = Clock::now();
  LasDriftWarp warp;
  warp.stats_.enabled = true;
  if (header.format != 1 && header.format != 3) {
    warp.stats_.reason = "no_gps_time";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  const auto nav_positions = NavigationPositions(scene);
  if (nav_positions.size() != scene.images.size()) {
    warp.stats_.reason = "missing_navigation";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  struct FrameAccum {
    Eigen::Vector3d nav = Eigen::Vector3d::Zero();
    Eigen::Vector3d sfm = Eigen::Vector3d::Zero();
    double week_sec = 0.0;
    double full_gps = 0.0;
    int count = 0;
  };
  std::map<int, FrameAccum> by_frame;
  Eigen::Vector3d cam_lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d cam_hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  for (const auto& exp : scene.images) {
    if (exp.id >= uncropped_model.images.size() || !uncropped_model.images[exp.id].registered)
      continue;
    const Eigen::Vector3d c_nav = nav_positions[exp.id];
    const Eigen::Vector3d c_sfm = uncropped_model.images[exp.id].pose.Center();
    if (!c_nav.allFinite() || !c_sfm.allFinite())
      continue;
    auto& acc = by_frame[exp.frame];
    acc.nav += c_nav;
    acc.sfm += c_sfm;
    acc.week_sec += exp.seconds + time_offset_s;
    acc.full_gps += ExposureTime(exp) + time_offset_s;
    ++acc.count;
    cam_lo = cam_lo.cwiseMin(c_nav);
    cam_hi = cam_hi.cwiseMax(c_nav);
  }

  std::vector<FrameAnchor> frames;
  frames.reserve(by_frame.size());
  for (const auto& [frame_id, acc] : by_frame) {
    (void)frame_id;
    if (acc.count <= 0)
      continue;
    const double inv = 1.0 / double(acc.count);
    FrameAnchor a;
    a.week_sec = acc.week_sec * inv;
    a.full_gps = acc.full_gps * inv;
    a.sort_time = a.full_gps;
    a.nav_center = acc.nav * inv;
    a.drift = (acc.sfm - acc.nav) * inv;
    frames.push_back(a);
  }
  if (frames.size() < kMinFrames) {
    warp.stats_.reason = "too_few_frames";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  // Stage 1: fast trajectory-drift check (zero LAS disk I/O for well-aligned scenes).
  {
    std::vector<FrameAnchor> probe_frames = frames;
    warp.SmoothAndIndex(probe_frames);
    if (warp.stats_.smooth_drift_med_m > kMaxSaneMedDriftM) {
      warp.stats_.reason = "excessive_median_drift";
      warp.stats_.seconds = Seconds(started);
      return warp;
    }
    if (warp.stats_.smooth_drift_p90_m < kTriggerP90M &&
        warp.stats_.smooth_drift_max_m < kTriggerMaxM) {
      warp.stats_.reason = "below_drift_threshold";
      warp.stats_.seconds = Seconds(started);
      return warp;
    }
  }

  // Stage 2: windowed LAS read across the full scan timeline for clock-mode detection and
  // SfM-to-LAS acceptance verification.
  std::vector<Eigen::Vector3d> sample_xyz;
  std::vector<double> sample_time;
  const Eigen::Vector3d margin = Eigen::Vector3d::Constant(25.0);
  if (!SampleLasWindowed(scene.las, header, cam_lo - margin, cam_hi + margin, sample_xyz,
                         sample_time)) {
    warp.stats_.reason = "las_sample_empty";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  std::string clock_mode;
  if (!DetectClockModeForFrames(sample_time, frames, clock_mode)) {
    warp.stats_.clock_mode = clock_mode;
    warp.stats_.reason = "unsynced_gps_time";
    warp.stats_.seconds = Seconds(started);
    return warp;
  }

  std::vector<Eigen::Vector3d> hq_sfm;
  hq_sfm.reserve(uncropped_model.points.size());
  for (const auto& pt : uncropped_model.points) {
    if (pt.track.size() >= 4 && std::isfinite(pt.error) && pt.error < 1.2 && pt.xyz.allFinite())
      hq_sfm.push_back(pt.xyz);
  }
  std::vector<Eigen::Vector3d> eval_sfm;
  if (!hq_sfm.empty()) {
    const size_t stride = std::max<size_t>(1, hq_sfm.size() / kMaxEvalSfmPoints);
    eval_sfm.reserve(std::min(hq_sfm.size(), kMaxEvalSfmPoints));
    for (size_t i = 0; i < hq_sfm.size() && eval_sfm.size() < kMaxEvalSfmPoints; i += stride)
      eval_sfm.push_back(hq_sfm[i]);
  }

  warp = BuildFromAnchors(std::move(frames), &sample_xyz, &sample_time, &eval_sfm, clock_mode);
  warp.stats_.seconds = Seconds(started);
  return warp;
}

}  // namespace geosun
