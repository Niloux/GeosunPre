#include "geometry/supervision.h"
#include "alignment/alignment.h"
#include "core/image_ops.h"
#include "gpu/supervision_kernels.h"
#include "gpu/inference.h"
#include "geometry/monocular.h"
#include "geometry/photometric.h"
#include "io/las.h"
#include "io/scene_bundle.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace geosun {
namespace {
#ifdef GEOSUN_DELIVERY_MODE
constexpr const char* SupervisionSource = "p_mono_v5";
constexpr const char* DepthSource = "p_adepth";
constexpr const char* DepthAlignment = "p_aalign_v1";
constexpr const char* NormalSource = "p_norm";
constexpr const char* NormalAlignment = "p_nalign_v1";
#else
constexpr const char* SupervisionSource = "moge2_anchored_v5";
constexpr const char* DepthSource = "moge2_anchored_dense";
constexpr const char* DepthAlignment = "sfm_las_coupled_irls_v1";
constexpr const char* NormalSource = "moge2_normals";
constexpr const char* NormalAlignment = "las_surfel_robust_v1";
#endif
constexpr const char* PhotoInput = "delivered_images";
constexpr const char* DepthFormat = "uint16_png_ssi";
constexpr const char* DepthType = "ray_distance";
constexpr const char* NormalFrame = "opencv_camera";
// SSI encoding maps valid [min_d, max_d] linearly onto [0.02, 1.0] * 65535 -> >= 1311.
constexpr uint16_t MinValidSsiDepth = 1311;
constexpr int MogeSkyFusionVersion = 3;
constexpr double MogeSkyMinWorldRayZ = -0.02;
constexpr int MogeSkyIgnoreMarginGridPx = 2;
constexpr double FarHorizonMinWorldRayZ = -0.35;
constexpr double FarHorizonExitRatio = 0.50;
constexpr double FarHorizonMinDepthM = 8.0;
constexpr int OutOfBoxIgnoreVersion = 1;
constexpr double OutOfBoxLasMarginM = 1.0;
constexpr double OutOfBoxDepthMarginM = 1.5;
constexpr int OutOfBoxMinCompArea = 16;

using namespace supervision_gpu;
constexpr size_t DepthBudget = 1024 * 1024 * 1024;
constexpr size_t PointChunk = 500000;
// Mask decoding, PNG encoding and read-back run beside the GPU with this many images in flight.
constexpr size_t Lookahead = 6;
// Device bytes per point of a normal-estimation slab, all buffers at their worst-case size.
constexpr size_t SlabPointBytes = 192;
constexpr size_t MaxSlabPoints = 64 * 1000 * 1000;
constexpr int SlabBins = 1 << 16;

struct RawBounds {
  Vec3i min, max;
};
bool Overlaps(const RawBounds& a, const RawBounds& b) {
  return a.min.x <= b.max.x && a.max.x >= b.min.x && a.min.y <= b.max.y &&
         a.max.y >= b.min.y && a.min.z <= b.max.z && a.max.z >= b.min.z;
}
bool Contains(const RawBounds& b, const std::array<int32_t, 3>& raw) {
  return raw[0] >= b.min.x && raw[0] <= b.max.x && raw[1] >= b.min.y && raw[1] <= b.max.y &&
         raw[2] >= b.min.z && raw[2] <= b.max.z;
}
Eigen::Vector3d WorkingToFile(const LasHeader& header, const Eigen::Vector3d& world) {
  if (!header.converted)
    return world;
  return (header.frame.rotation.conjugate() * (world - header.frame.translation)) /
         header.frame.scale;
}
int32_t ClampRawCoord(double value) {
  constexpr double lo = double(std::numeric_limits<int32_t>::lowest());
  constexpr double hi = double(std::numeric_limits<int32_t>::max());
  if (!std::isfinite(value))
    return value < 0 ? std::numeric_limits<int32_t>::lowest()
                     : std::numeric_limits<int32_t>::max();
  return int32_t(std::clamp(value, lo, hi));
}
RawBounds WorldBoxToRawBounds(const LasHeader& header, const Eigen::Vector3d& lo,
                              const Eigen::Vector3d& hi) {
  Eigen::Vector3d file_lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()),
                  file_hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  for (int mask = 0; mask < 8; ++mask) {
    const Eigen::Vector3d corner(mask & 1 ? hi.x() : lo.x(), mask & 2 ? hi.y() : lo.y(),
                                 mask & 4 ? hi.z() : lo.z());
    const Eigen::Vector3d f = WorkingToFile(header, corner);
    file_lo = file_lo.cwiseMin(f);
    file_hi = file_hi.cwiseMax(f);
  }
  Eigen::Array3d r_lo, r_hi;
  for (int k = 0; k < 3; ++k) {
    const double a = (file_lo[k] - header.origin[k]) / header.scale[k],
                 b = (file_hi[k] - header.origin[k]) / header.scale[k];
    r_lo[k] = std::floor(std::min(a, b));
    r_hi[k] = std::ceil(std::max(a, b));
  }
  return {Vec3i{ClampRawCoord(r_lo[0]), ClampRawCoord(r_lo[1]), ClampRawCoord(r_lo[2])},
          Vec3i{ClampRawCoord(r_hi[0]), ClampRawCoord(r_hi[1]), ClampRawCoord(r_hi[2])}};
}
std::optional<RawBounds> ModelReachBounds(const LasHeader& header, const Reconstruction& model,
                                          double reach_m) {
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()),
                  hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  bool any = false;
  for (const auto& img : model.images)
    if (img.registered) {
      const auto c = img.pose.Center();
      lo = lo.cwiseMin(c);
      hi = hi.cwiseMax(c);
      any = true;
    }
  if (!any)
    return std::nullopt;
  return WorldBoxToRawBounds(header, lo - Eigen::Vector3d::Constant(reach_m),
                             hi + Eigen::Vector3d::Constant(reach_m));
}
RawBounds BatchReachBounds(const LasHeader& header, const Reconstruction& model,
                           const ShutterMotion* motion, const std::vector<uint32_t>& images,
                           size_t first, size_t count, uint32_t cid) {
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()),
                  hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  double max_shift = 0;
  for (size_t j = 0; j < count; ++j) {
    const uint32_t id = images[first + j];
    const auto c = model.images[id].pose.Center();
    lo = lo.cwiseMin(c);
    hi = hi.cwiseMax(c);
    if (motion)
      max_shift = std::max(max_shift, (motion->readout[cid] * motion->velocity[id]).norm());
  }
  const double reach = MaxDepth + 2.0 + 1.5 * max_shift;
  return WorldBoxToRawBounds(header, lo - Eigen::Vector3d::Constant(reach),
                             hi + Eigen::Vector3d::Constant(reach));
}
struct PointTransfer {
  HostBuffer host;
  DeviceBuffer device;
  ComputeEvent copied, consumed;
  bool used = false;
  explicit PointTransfer(bool streaming)
      : host(streaming ? PointChunk * sizeof(Surfel) : 0),
        device(streaming ? PointChunk * sizeof(Surfel) : 0) {}
};
class LasPointCache {
  struct SurfelChunk {
    uint64_t offset = 0;
    uint32_t count = 0;
    RawBounds bounds{};
  };
  std::unique_ptr<DeviceBuffer> resident_;
  std::array<std::unique_ptr<PointTransfer>, 2> transfers_;
  // Drain both streams before releasing any buffers, including constructor failure.
  ComputeStream compute_, upload_;
  fs::path coordinates_file_, file_;
  std::shared_ptr<const LasReachData> reach_data_;
  uint64_t count_ = 0;
  size_t slabs_ = 0;
  SurfelStats stats_;
  std::vector<SurfelChunk> chunks_;

 public:
  ~LasPointCache() {
    compute_.Synchronize();
    upload_.Synchronize();
    std::error_code ec;
    if (!reach_data_ && !coordinates_file_.empty())
      fs::remove(coordinates_file_, ec);
    if (!file_.empty())
      fs::remove(file_, ec);
  }
  std::shared_ptr<const LasReachData> ReachData() const { return reach_data_; }
  LasPointCache(const fs::path& las, const LasHeader& header, const fs::path& output, int cache_mb,
                const Reconstruction* model = nullptr, bool save_rgb = false,
                std::promise<std::shared_ptr<const LasReachData>>* reach_promise = nullptr) {
    struct ReachPromiseNotifier {
      std::promise<std::shared_ptr<const LasReachData>>* promise = nullptr;
      bool fulfilled = false;
      void Fulfill(std::shared_ptr<const LasReachData> data) {
        if (promise && !fulfilled) {
          fulfilled = true;
          promise->set_value(std::move(data));
        }
      }
      ~ReachPromiseNotifier() { Fulfill(nullptr); }
    } reach_notifier{reach_promise};

    static_assert(sizeof(Vec3i) == 3 * sizeof(int32_t));
    fs::create_directories(output);
    // Kept coordinates go to a compact file with a histogram along the longest axis, which
    // splits normal estimation into slabs that fit the device together with their halo.
    // Slabs split the file's integer coordinates, before any frame conversion.
    const Eigen::Vector3d extent = header.file_upper - header.file_lower;
    int axis = 0;
    for (int k = 1; k < 3; ++k)
      if (extent[k] > extent[axis])
        axis = k;
    double lower = std::floor((header.file_lower[axis] - header.origin[axis]) /
                              header.scale[axis]),
           upper = std::ceil((header.file_upper[axis] - header.origin[axis]) /
                             header.scale[axis]);
    const auto reach_bounds = model ? ModelReachBounds(header, *model, MaxDepth + 2.5)
                                    : std::nullopt;
    if (reach_bounds) {
      const int32_t rlo = axis == 0 ? reach_bounds->min.x
                        : axis == 1 ? reach_bounds->min.y
                                    : reach_bounds->min.z;
      const int32_t rhi = axis == 0 ? reach_bounds->max.x
                        : axis == 1 ? reach_bounds->max.y
                                    : reach_bounds->max.z;
      lower = std::max(lower, double(rlo));
      upper = std::min(upper, double(rhi));
      if (upper < lower)
        upper = lower;
    }
    const double bin_width = std::max(1., (upper - lower + 1) / SlabBins);
    std::vector<uint64_t> histogram(SlabBins);
    auto bin = [&](int raw) {
      return std::clamp(int(std::floor((raw - lower) / bin_width)), 0, SlabBins - 1);
    };
    const bool write_rgb = save_rgb && (header.format == 2 || header.format == 3);
    coordinates_file_ = output / "las-coordinates.cache";
    std::shared_ptr<LasReachData> reach;
    if (save_rgb) {
      reach = std::make_shared<LasReachData>();
      reach->coordinates_file = coordinates_file_;
      if (write_rgb)
        reach->rgb_file = output / "las-rgb.cache";
      reach->cleanup_dir = output;
      reach->source_metadata = FileMetadata(las);
      reach->total_records = header.count;
      reach->has_rgb = write_rgb;
      reach_data_ = reach;
    }
    const int32_t inf32 = std::numeric_limits<int32_t>::max();
    Vec3i min_kept_raw{inf32, inf32, inf32};
    const auto& coordinates = coordinates_file_;
    uint64_t excluded_count = 0, out_of_reach_count = 0;
    {
      std::vector<char> packed_io(4ULL << 20);
      std::ofstream packed;
      packed.rdbuf()->pubsetbuf(packed_io.data(), std::streamsize(packed_io.size()));
      packed.open(coordinates, std::ios::binary);
      if (!packed)
        throw std::runtime_error("Cannot create LAS coordinate cache");
      std::vector<char> rgb_io(write_rgb ? (4ULL << 20) : 0);
      std::ofstream rgb_out;
      if (write_rgb) {
        rgb_out.rdbuf()->pubsetbuf(rgb_io.data(), std::streamsize(rgb_io.size()));
        rgb_out.open(reach->rgb_file, std::ios::binary);
        if (!rgb_out)
          throw std::runtime_error("Cannot create LAS RGB cache");
      }
      std::vector<Vec3i> kept;
      std::vector<std::array<uint16_t, 3>> kept_rgb;
      ScanLas(las, header, [&](uint64_t, const std::vector<LasPoint>& chunk) {
        kept.clear();
        if (write_rgb)
          kept_rgb.clear();
        for (const auto& point : chunk) {
          if (!KeepLasPoint(point)) {
            ++excluded_count;
            continue;
          }
          if (reach_bounds && !Contains(*reach_bounds, point.raw)) {
            ++out_of_reach_count;
            continue;
          }
          kept.push_back(Vec3i{point.raw[0], point.raw[1], point.raw[2]});
          min_kept_raw = Vec3i{std::min(min_kept_raw.x, point.raw[0]),
                               std::min(min_kept_raw.y, point.raw[1]),
                               std::min(min_kept_raw.z, point.raw[2])};
          if (write_rgb)
            kept_rgb.push_back(point.rgb);
          ++histogram[bin(point.raw[axis])];
        }
        packed.write(reinterpret_cast<const char*>(kept.data()),
                     std::streamsize(kept.size() * sizeof(Vec3i)));
        if (!packed)
          throw std::runtime_error("Cannot write LAS coordinate cache");
        if (write_rgb) {
          rgb_out.write(reinterpret_cast<const char*>(kept_rgb.data()),
                        std::streamsize(kept_rgb.size() * sizeof(std::array<uint16_t, 3>)));
          if (!rgb_out)
            throw std::runtime_error("Cannot write LAS RGB cache");
        }
        count_ += kept.size();
      });
      packed.close();
      if (!packed)
        throw std::runtime_error("Incomplete LAS coordinate cache write");
      if (write_rgb) {
        rgb_out.close();
        if (!rgb_out)
          throw std::runtime_error("Incomplete LAS RGB cache write");
      }
    }
    if (!count_)
      throw std::runtime_error("No valid LAS points within camera reach");
    if (reach) {
      reach->kept_count = count_;
      reach->excluded_count = excluded_count;
      reach->out_of_reach_count = out_of_reach_count;
      reach_notifier.Fulfill(reach_data_);
    } else {
      reach_notifier.Fulfill(nullptr);
    }
    const auto mem = QueryDeviceMemory();
    const size_t budget = std::min(size_t(cache_mb) * 1024 * 1024, mem.free_bytes / 4);
    const Vec3f scale{float(header.scale.x()), float(header.scale.y()), float(header.scale.z())};

    fs::path slab_coords_path = coordinates_file_;
    fs::path dedup_temp_file;
    struct DedupTempGuard {
      fs::path& path;
      ~DedupTempGuard() {
        if (!path.empty()) {
          std::error_code ec;
          fs::remove(path, ec);
        }
      }
    } dedup_guard{dedup_temp_file};

    const uint64_t vram_cap =
        std::min<uint64_t>(uint64_t(budget / sizeof(Surfel)), 100000000ULL);
    std::vector<Vec3i> chunk(PointChunk), own, rest;
    if (vram_cap > 0 && count_ > vram_cap) {
      constexpr size_t kMaxDedupSlabPoints = 14000000ULL;
      constexpr uint64_t kProbeTarget = 10000000ULL;
      constexpr uint64_t kDedupTarget = 10000000ULL;
      auto axis_val = [&](const Vec3i& p) -> int32_t {
        return axis == 0 ? p.x : axis == 1 ? p.y : p.z;
      };
      const int32_t min_kept_a = axis_val(min_kept_raw);
      const double axis_scale = header.scale[axis];

      // Pick a contiguous histogram range near the median point density for probing.
      int mid_b = 0;
      uint64_t prefix = 0;
      for (; mid_b < SlabBins - 1; ++mid_b) {
        prefix += histogram[size_t(mid_b)];
        if (prefix >= count_ / 2)
          break;
      }
      int p_first = mid_b, p_last = mid_b + 1;
      uint64_t probe_hist_count = histogram[size_t(mid_b)];
      while ((p_first > 0 || p_last < SlabBins) && probe_hist_count < kProbeTarget) {
        bool grew = false;
        if (p_first > 0 &&
            (probe_hist_count + histogram[size_t(p_first - 1)] <= kMaxDedupSlabPoints ||
             probe_hist_count == 0)) {
          --p_first;
          probe_hist_count += histogram[size_t(p_first)];
          grew = true;
        }
        if (p_last < SlabBins &&
            (probe_hist_count + histogram[size_t(p_last)] <= kMaxDedupSlabPoints ||
             probe_hist_count == 0)) {
          probe_hist_count += histogram[size_t(p_last)];
          ++p_last;
          grew = true;
        }
        if (!grew)
          break;
      }
      std::vector<Vec3i> probe_pts;
      probe_pts.reserve(static_cast<size_t>(std::min<uint64_t>(probe_hist_count, kMaxDedupSlabPoints)));
      {
        std::vector<char> probe_io(4ULL << 20);
        std::ifstream packed;
        packed.rdbuf()->pubsetbuf(probe_io.data(), std::streamsize(probe_io.size()));
        packed.open(coordinates_file_, std::ios::binary);
        if (!packed)
          throw std::runtime_error("Cannot read LAS coordinate cache for dedup probe");
        for (uint64_t read = 0; read < count_; read += PointChunk) {
          const size_t n = size_t(std::min<uint64_t>(PointChunk, count_ - read));
          if (!packed.read(reinterpret_cast<char*>(chunk.data()),
                           std::streamsize(n * sizeof(Vec3i))))
            throw std::runtime_error("Truncated LAS coordinate cache during dedup probe");
          for (size_t i = 0; i < n; ++i) {
            const int b = bin(axis_val(chunk[i]));
            if (b >= p_first && b < p_last) {
              probe_pts.push_back(chunk[i]);
              if (probe_pts.size() >= kMaxDedupSlabPoints)
                break;
            }
          }
          if (probe_pts.size() >= kMaxDedupSlabPoints)
            break;
        }
      }
      const std::array<float, 3> kVoxels{0.005f, 0.0075f, 0.010f};
      float chosen_voxel = kVoxels.back();
      if (!probe_pts.empty()) {
        for (float v : kVoxels) {
          const auto probed =
              DedupVoxelCentroids(probe_pts, min_kept_raw, scale, v, compute_.Handle());
          const double est_total =
              double(probed.size()) / double(probe_pts.size()) * double(count_);
          if (est_total <= double(vram_cap) * 0.92) {
            chosen_voxel = v;
            break;
          }
        }
      }
      std::vector<Vec3i>().swap(probe_pts);

      // Partition along voxel-aligned cuts so identical 3D voxels stay in one slab.
      std::vector<int64_t> cut_vx;
      uint64_t acc = 0;
      for (int b = 0; b < SlabBins; ++b) {
        if (acc > 0 && acc + histogram[size_t(b)] > kDedupTarget) {
          const double raw_edge = lower + b * bin_width;
          const int64_t vx =
              int64_t(std::llround((raw_edge - double(min_kept_a)) * axis_scale / chosen_voxel));
          if (cut_vx.empty() || vx > cut_vx.back())
            cut_vx.push_back(vx);
          acc = 0;
        }
        acc += histogram[size_t(b)];
      }
      cut_vx.push_back(std::numeric_limits<int64_t>::max());
      const double inv_voxel = 1.0 / double(chosen_voxel);
      auto slab_of = [&](const Vec3i& p) -> int {
        const int64_t bin_a =
            int64_t(std::floor(double(int64_t(axis_val(p)) - min_kept_a) * axis_scale * inv_voxel));
        return int(std::upper_bound(cut_vx.begin(), cut_vx.end() - 1, bin_a) - cut_vx.begin());
      };

      dedup_temp_file = output / "las-dedup.cache";
      std::vector<char> dedup_out_io(4ULL << 20);
      std::ofstream dedup_out;
      dedup_out.rdbuf()->pubsetbuf(dedup_out_io.data(), std::streamsize(dedup_out_io.size()));
      dedup_out.open(dedup_temp_file, std::ios::binary);
      if (!dedup_out)
        throw std::runtime_error("Cannot create LAS dedup cache");
      std::fill(histogram.begin(), histogram.end(), 0);
      const uint64_t orig_count = count_;
      uint64_t dedup_total = 0;

      auto run_voxel_aligned_chunk = [&](auto& self, size_t begin, size_t end) -> void {
        const size_t n = end - begin;
        if (n == 0)
          return;
        if (n <= kMaxDedupSlabPoints) {
          std::vector<Vec3i> slice;
          if (!(begin == 0 && end == own.size()))
            slice.assign(own.begin() + std::ptrdiff_t(begin), own.begin() + std::ptrdiff_t(end));
          const std::vector<Vec3i>& input = (begin == 0 && end == own.size()) ? own : slice;
          const auto out =
              DedupVoxelCentroids(input, min_kept_raw, scale, chosen_voxel, compute_.Handle());
          if (!out.empty()) {
            dedup_out.write(reinterpret_cast<const char*>(out.data()),
                            std::streamsize(out.size() * sizeof(Vec3i)));
            if (!dedup_out)
              throw std::runtime_error("Cannot write LAS dedup cache");
            for (const auto& q : out)
              ++histogram[size_t(bin(axis_val(q)))];
            dedup_total += out.size();
          }
          return;
        }
        int64_t lo_va = std::numeric_limits<int64_t>::max(),
                hi_va = std::numeric_limits<int64_t>::lowest();
        for (size_t i = begin; i < end; ++i) {
          const int64_t va = int64_t(
              std::floor(double(int64_t(axis_val(own[i])) - min_kept_a) * axis_scale * inv_voxel));
          lo_va = std::min(lo_va, va);
          hi_va = std::max(hi_va, va);
        }
        if (lo_va == hi_va) {
          for (size_t i = begin; i < end; i += kMaxDedupSlabPoints)
            self(self, i, std::min(end, i + kMaxDedupSlabPoints));
          return;
        }
        const int64_t mid_va = lo_va + (hi_va - lo_va) / 2;
        const auto mid_it =
            std::partition(own.begin() + std::ptrdiff_t(begin), own.begin() + std::ptrdiff_t(end),
                           [&](const Vec3i& p) {
                             const int64_t va = int64_t(std::floor(
                                 double(int64_t(axis_val(p)) - min_kept_a) * axis_scale * inv_voxel));
                             return va <= mid_va;
                           });
        const size_t mid = size_t(mid_it - own.begin());
        self(self, begin, mid);
        self(self, mid, end);
      };

      constexpr size_t kDedupGroup = 64;
      for (size_t g_start = 0; g_start < cut_vx.size(); g_start += kDedupGroup) {
        const size_t g_end = std::min(cut_vx.size(), g_start + kDedupGroup);
        const size_t g_n = g_end - g_start;
        struct DedupScratch {
          fs::path path;
          std::vector<char> io_buf;
          std::ofstream out;
          std::vector<Vec3i> buf;
          size_t count = 0;
          ~DedupScratch() {
            out.close();
            std::error_code ec;
            if (!path.empty())
              fs::remove(path, ec);
          }
        };
        std::deque<DedupScratch> group(g_n);
        constexpr size_t kBufPoints = 32768;
        for (size_t s = 0; s < g_n; ++s) {
          auto& sc = group[s];
          sc.path = output / ("dedup-slab-" + std::to_string(g_start + s) + ".bin");
          sc.io_buf.resize(256ULL << 10);
          sc.out.rdbuf()->pubsetbuf(sc.io_buf.data(), std::streamsize(sc.io_buf.size()));
          sc.out.open(sc.path, std::ios::binary);
          if (!sc.out)
            throw std::runtime_error("Cannot create LAS dedup slab cache");
          sc.buf.reserve(kBufPoints);
        }
        {
          std::vector<char> scatter_io(4ULL << 20);
          std::ifstream packed;
          packed.rdbuf()->pubsetbuf(scatter_io.data(), std::streamsize(scatter_io.size()));
          packed.open(coordinates_file_, std::ios::binary);
          if (!packed)
            throw std::runtime_error("Cannot read LAS coordinate cache for dedup");
          for (uint64_t read = 0; read < orig_count; read += PointChunk) {
            const size_t n = size_t(std::min<uint64_t>(PointChunk, orig_count - read));
            if (!packed.read(reinterpret_cast<char*>(chunk.data()),
                             std::streamsize(n * sizeof(Vec3i))))
              throw std::runtime_error("Truncated LAS coordinate cache during dedup");
            for (size_t i = 0; i < n; ++i) {
              const int s = slab_of(chunk[i]);
              if (s < int(g_start) || s >= int(g_end))
                continue;
              auto& sc = group[size_t(s) - g_start];
              sc.buf.push_back(chunk[i]);
              ++sc.count;
              if (sc.buf.size() == kBufPoints) {
                sc.out.write(reinterpret_cast<const char*>(sc.buf.data()),
                             std::streamsize(sc.buf.size() * sizeof(Vec3i)));
                if (!sc.out)
                  throw std::runtime_error("Cannot write LAS dedup slab cache");
                sc.buf.clear();
              }
            }
          }
        }
        for (size_t s = 0; s < g_n; ++s) {
          auto& sc = group[s];
          if (!sc.buf.empty()) {
            sc.out.write(reinterpret_cast<const char*>(sc.buf.data()),
                         std::streamsize(sc.buf.size() * sizeof(Vec3i)));
            if (!sc.out)
              throw std::runtime_error("Cannot write LAS dedup slab cache");
            sc.buf.clear();
          }
          sc.out.close();
          if (!sc.out)
            throw std::runtime_error("Incomplete LAS dedup slab cache");
          if (sc.count == 0)
            continue;
          own.resize(sc.count);
          {
            std::ifstream in_slab(sc.path, std::ios::binary);
            if (!in_slab ||
                !in_slab.read(reinterpret_cast<char*>(own.data()),
                              std::streamsize(sc.count * sizeof(Vec3i))))
              throw std::runtime_error("Cannot read LAS dedup slab cache");
          }
          std::error_code ec;
          fs::remove(sc.path, ec);
          run_voxel_aligned_chunk(run_voxel_aligned_chunk, 0, own.size());
        }
      }
      dedup_out.close();
      if (!dedup_out || dedup_total == 0)
        throw std::runtime_error("Incomplete LAS dedup cache");
      count_ = dedup_total;
      slab_coords_path = dedup_temp_file;
      Log("LAS voxel dedup (" + std::to_string(int(std::lround(chosen_voxel * 1000.f))) + "mm): " +
          std::to_string(orig_count) + " -> " + std::to_string(count_) + " points");
    }

    // Decide GPU residency BEFORE sizing normal-estimation slabs so slab buffers never overcommit
    // VRAM on top of a large resident surfel buffer (e.g. 12-24 GB GPUs).
    const auto live_mem = QueryDeviceMemory();
    const size_t resident_bytes = size_t(count_) * sizeof(Surfel);
    const size_t resident_limit = LasResidentBudgetBytes(cache_mb, live_mem.free_bytes);
    if (resident_bytes <= resident_limit) {
      try {
        resident_ = std::make_unique<DeviceBuffer>(resident_bytes);
      } catch (const std::exception&) {
        resident_.reset();
      }
    }
    const uint64_t max_bin = *std::max_element(histogram.begin(), histogram.end());
    auto slab_plan = EvaluateLasSlabPlan(QueryDeviceMemory().free_bytes, max_bin, bool(resident_));
    if (resident_ && !slab_plan.keep_resident) {
      resident_.reset();
      slab_plan = EvaluateLasSlabPlan(QueryDeviceMemory().free_bytes, max_bin, false);
    }

    // Halo points hold every neighbour of an own point together with that neighbour's own
    // neighbours, whose spacing the stray test reads.
    const double halo = (2 * NormalRings + 1) * NormalCell / header.scale[axis];
    struct SlabOverflowRetry {};
    std::ofstream surfels;
    uint64_t stored = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
      const size_t capacity = slab_plan.capacity;
      const size_t own_capacity = slab_plan.own_capacity;
      // Each slab is a run of histogram bins; its points own the surfels they produce.
      std::vector<std::pair<int, int>> slabs;
      uint64_t filled = 0;
      for (int b = 0, first = 0; b < SlabBins; ++b) {
        if (histogram[b] > own_capacity)
          throw std::runtime_error("LAS normal slab bin exceeds device capacity");
        if (filled + histogram[b] > own_capacity) {
          slabs.emplace_back(first, b);
          first = b;
          filled = 0;
        }
        filled += histogram[b];
        if (b == SlabBins - 1)
          slabs.emplace_back(first, SlabBins);
      }
      chunks_.clear();
      stats_ = {};
      stored = 0;
      slabs_ = 0;
      if (!resident_) {
        file_ = output / "las-surfels.cache";
        surfels.open(file_, std::ios::binary | std::ios::trunc);
        if (!surfels)
          throw std::runtime_error("Cannot create LAS surfel cache");
      }
      auto commit_slab = [&](size_t mine, const Vec3i& origin) {
        if (mine == 0)
          return;
        const auto result = SlabSurfels(own, mine, origin, scale, compute_.Handle(), stats_);
        for (size_t base = 0; base < result.size(); base += PointChunk) {
          const size_t n = std::min(PointChunk, result.size() - base);
          Vec3i cmin = result[base].raw, cmax = result[base].raw;
          for (size_t k = 1; k < n; ++k) {
            const auto& raw = result[base + k].raw;
            cmin =
                Vec3i{std::min(cmin.x, raw.x), std::min(cmin.y, raw.y), std::min(cmin.z, raw.z)};
            cmax =
                Vec3i{std::max(cmax.x, raw.x), std::max(cmax.y, raw.y), std::max(cmax.z, raw.z)};
          }
          chunks_.push_back({stored + base, uint32_t(n), {cmin, cmax}});
        }
        if (resident_)
          CopyH2D(static_cast<Surfel*>(resident_->data) + stored, result.data(),
                  result.size() * sizeof(Surfel));
        else {
          surfels.write(reinterpret_cast<const char*>(result.data()),
                        std::streamsize(result.size() * sizeof(Surfel)));
          if (!surfels)
            throw std::runtime_error("Cannot write LAS surfel cache");
        }
        stored += result.size();
        ++slabs_;
      };

      try {
        if (slabs.size() == 1) {
          const auto [first, last] = slabs[0];
          const double lo = lower + first * bin_width,
                       hi = last == SlabBins ? std::numeric_limits<double>::infinity()
                                             : lower + last * bin_width;
          own.clear();
          rest.clear();
          Vec3i origin{inf32, inf32, inf32};
          std::vector<char> slab_io(4ULL << 20);
          std::ifstream packed;
          packed.rdbuf()->pubsetbuf(slab_io.data(), std::streamsize(slab_io.size()));
          packed.open(slab_coords_path, std::ios::binary);
          if (!packed)
            throw std::runtime_error("Cannot read LAS coordinate cache");
          for (uint64_t read = 0; read < count_; read += PointChunk) {
            const size_t n = size_t(std::min<uint64_t>(PointChunk, count_ - read));
            if (!packed.read(reinterpret_cast<char*>(chunk.data()),
                             std::streamsize(n * sizeof(Vec3i))))
              throw std::runtime_error("Truncated LAS coordinate cache");
            for (size_t i = 0; i < n; ++i) {
              const auto& p = chunk[i];
              const int a = axis == 0 ? p.x : axis == 1 ? p.y : p.z, b = bin(a);
              const bool mine = b >= first && b < last;
              if (!mine && (a < lo - halo || a >= hi + halo))
                continue;
              (mine ? own : rest).push_back(p);
              origin =
                  Vec3i{std::min(origin.x, p.x), std::min(origin.y, p.y), std::min(origin.z, p.z)};
            }
            if (own.size() + rest.size() > capacity) {
              if (resident_)
                throw SlabOverflowRetry{};
              throw std::runtime_error("LAS normal slab and halo exceed device capacity");
            }
          }
          const size_t mine = own.size();
          own.insert(own.end(), rest.begin(), rest.end());
          commit_slab(mine, origin);
        } else {
          // Single sequential read partitions coordinates into per-slab own/halo scratch files in
          // groups of up to 32 slabs to stay far below open-file limits.
          constexpr size_t kSlabGroup = 32;
          for (size_t g_start = 0; g_start < slabs.size(); g_start += kSlabGroup) {
            const size_t g_end = std::min(slabs.size(), g_start + kSlabGroup);
            const size_t g_n = g_end - g_start;
            struct SlabScratch {
              fs::path own_path, halo_path;
              std::vector<char> own_io, halo_io;
              std::ofstream own_out, halo_out;
              std::vector<Vec3i> own_buf, halo_buf;
              Vec3i origin{0, 0, 0};
              size_t own_count = 0, halo_count = 0;
              double lo = 0.0, hi = 0.0;
              int first = 0, last = 0;
              ~SlabScratch() {
                own_out.close();
                halo_out.close();
                std::error_code ec;
                if (!own_path.empty())
                  fs::remove(own_path, ec);
                if (!halo_path.empty())
                  fs::remove(halo_path, ec);
              }
            };
            std::deque<SlabScratch> group(g_n);
            std::vector<int> bin_to_local(SlabBins, -1);
            constexpr size_t kBufPoints = 32768;
            for (size_t s = 0; s < g_n; ++s) {
              const size_t abs_s = g_start + s;
              auto& sc = group[s];
              sc.first = slabs[abs_s].first;
              sc.last = slabs[abs_s].second;
              sc.lo = lower + sc.first * bin_width;
              sc.hi = sc.last == SlabBins ? std::numeric_limits<double>::infinity()
                                          : lower + sc.last * bin_width;
              sc.origin = Vec3i{inf32, inf32, inf32};
              sc.own_path = output / ("slab-" + std::to_string(abs_s) + "-own.bin");
              sc.halo_path = output / ("slab-" + std::to_string(abs_s) + "-halo.bin");
              sc.own_io.resize(1ULL << 20);
              sc.halo_io.resize(1ULL << 19);
              sc.own_out.rdbuf()->pubsetbuf(sc.own_io.data(), std::streamsize(sc.own_io.size()));
              sc.halo_out.rdbuf()->pubsetbuf(sc.halo_io.data(), std::streamsize(sc.halo_io.size()));
              sc.own_out.open(sc.own_path, std::ios::binary);
              sc.halo_out.open(sc.halo_path, std::ios::binary);
              if (!sc.own_out || !sc.halo_out)
                throw std::runtime_error("Cannot create LAS slab partition cache");
              sc.own_buf.reserve(kBufPoints);
              sc.halo_buf.reserve(kBufPoints);
              for (int b = sc.first; b < sc.last; ++b)
                bin_to_local[size_t(b)] = int(s);
            }
            auto flush_vec = [](std::ofstream& os, std::vector<Vec3i>& v) {
              if (v.empty())
                return;
              os.write(reinterpret_cast<const char*>(v.data()),
                       std::streamsize(v.size() * sizeof(Vec3i)));
              if (!os)
                throw std::runtime_error("Cannot write LAS slab partition cache");
              v.clear();
            };
            {
              std::vector<char> slab_io(4ULL << 20);
              std::ifstream packed;
              packed.rdbuf()->pubsetbuf(slab_io.data(), std::streamsize(slab_io.size()));
              packed.open(slab_coords_path, std::ios::binary);
              if (!packed)
                throw std::runtime_error("Cannot read LAS coordinate cache");
              for (uint64_t read = 0; read < count_; read += PointChunk) {
                const size_t n = size_t(std::min<uint64_t>(PointChunk, count_ - read));
                if (!packed.read(reinterpret_cast<char*>(chunk.data()),
                                 std::streamsize(n * sizeof(Vec3i))))
                  throw std::runtime_error("Truncated LAS coordinate cache");
                for (size_t i = 0; i < n; ++i) {
                  const auto& p = chunk[i];
                  const int a = axis == 0 ? p.x : axis == 1 ? p.y : p.z;
                  const int b = bin(a);
                  const int own_local = bin_to_local[size_t(b)];
                  if (own_local >= 0) {
                    auto& sc = group[size_t(own_local)];
                    sc.own_buf.push_back(p);
                    ++sc.own_count;
                    sc.origin = Vec3i{std::min(sc.origin.x, p.x), std::min(sc.origin.y, p.y),
                                      std::min(sc.origin.z, p.z)};
                    if (sc.own_buf.size() == kBufPoints)
                      flush_vec(sc.own_out, sc.own_buf);
                  }
                  for (size_t s = 0; s < g_n; ++s) {
                    if (int(s) == own_local)
                      continue;
                    auto& sc = group[s];
                    if (a < sc.lo - halo)
                      break;
                    if (a >= sc.hi + halo)
                      continue;
                    sc.halo_buf.push_back(p);
                    ++sc.halo_count;
                    sc.origin = Vec3i{std::min(sc.origin.x, p.x), std::min(sc.origin.y, p.y),
                                      std::min(sc.origin.z, p.z)};
                    if (sc.halo_buf.size() == kBufPoints)
                      flush_vec(sc.halo_out, sc.halo_buf);
                  }
                }
              }
            }
            for (size_t s = 0; s < g_n; ++s) {
              auto& sc = group[s];
              flush_vec(sc.own_out, sc.own_buf);
              flush_vec(sc.halo_out, sc.halo_buf);
              sc.own_out.close();
              sc.halo_out.close();
              if (!sc.own_out || !sc.halo_out)
                throw std::runtime_error("Incomplete LAS slab partition cache");
              if (sc.own_count == 0)
                continue;
              if (sc.own_count + sc.halo_count > capacity) {
                if (resident_)
                  throw SlabOverflowRetry{};
                throw std::runtime_error("LAS normal slab and halo exceed device capacity");
              }
              own.resize(sc.own_count + sc.halo_count);
              {
                std::ifstream in_own(sc.own_path, std::ios::binary);
                if (!in_own ||
                    !in_own.read(reinterpret_cast<char*>(own.data()),
                                 std::streamsize(sc.own_count * sizeof(Vec3i))))
                  throw std::runtime_error("Cannot read LAS slab own partition");
              }
              if (sc.halo_count > 0) {
                std::ifstream in_halo(sc.halo_path, std::ios::binary);
                if (!in_halo ||
                    !in_halo.read(reinterpret_cast<char*>(own.data() + sc.own_count),
                                  std::streamsize(sc.halo_count * sizeof(Vec3i))))
                  throw std::runtime_error("Cannot read LAS slab halo partition");
              }
              std::error_code ec;
              fs::remove(sc.own_path, ec);
              fs::remove(sc.halo_path, ec);
              commit_slab(sc.own_count, sc.origin);
            }
          }
        }
        break;
      } catch (const SlabOverflowRetry&) {
        compute_.Synchronize();
        resident_.reset();
        slab_plan = EvaluateLasSlabPlan(QueryDeviceMemory().free_bytes, max_bin, false);
      }
    }
    if (!reach_data_)
      fs::remove(coordinates_file_);
    coordinates_file_.clear();
    if (stored != count_)
      throw std::runtime_error("LAS normal slabs do not cover every kept point");
    if (!resident_) {
      surfels.close();
      if (!surfels)
        throw std::runtime_error("Incomplete LAS surfel cache write");
    }
    for (auto& slot : transfers_)
      slot = std::make_unique<PointTransfer>(!resident_);
    Log("LAS surfels: " + std::to_string(count_) + " points, " + std::to_string(stats_.normals) +
        " with normals, " + std::to_string(slabs_) + " slabs, " +
        (resident_ ? "GPU cache" : "compact file with double-buffered upload"));
  }
 private:
  template <class Run>
  void StreamSurfelChunks(const RawBounds* batch_bounds, Run&& run) {
    if (resident_) {
      const Surfel* base = static_cast<const Surfel*>(resident_->data);
      constexpr uint64_t kMaxCoalescedCount = 32000000ULL;
      bool have_run = false;
      uint64_t run_offset = 0;
      uint64_t run_count = 0;
      for (const auto& chunk : chunks_) {
        if (batch_bounds && !Overlaps(chunk.bounds, *batch_bounds))
          continue;
        if (have_run && chunk.offset == run_offset + run_count &&
            run_count + chunk.count <= kMaxCoalescedCount) {
          run_count += chunk.count;
        } else {
          if (have_run)
            run(base + run_offset, uint32_t(run_count));
          run_offset = chunk.offset;
          run_count = chunk.count;
          have_run = true;
        }
      }
      if (have_run)
        run(base + run_offset, uint32_t(run_count));
      return;
    }
    std::ifstream packed(file_, std::ios::binary);
    if (!packed)
      throw std::runtime_error("Cannot read LAS surfel cache");
    size_t index = 0;
    uint64_t file_offset = 0;
    for (const auto& chunk : chunks_) {
      if (batch_bounds && !Overlaps(chunk.bounds, *batch_bounds))
        continue;
      PointTransfer* transfer = transfers_[index++ % transfers_.size()].get();
      if (transfer->used)
        transfer->copied.Synchronize();
      if (file_offset != chunk.offset) {
        packed.seekg(std::streamoff(chunk.offset * sizeof(Surfel)), std::ios::beg);
        if (!packed)
          throw std::runtime_error("Cannot seek LAS surfel cache");
        file_offset = chunk.offset;
      }
      const size_t bytes = size_t(chunk.count) * sizeof(Surfel);
      if (!packed.read(reinterpret_cast<char*>(transfer->host.data), std::streamsize(bytes)))
        throw std::runtime_error("Truncated LAS surfel cache");
      file_offset += chunk.count;
      if (transfer->used)
        upload_.Wait(transfer->consumed);
      CopyH2DAsync(transfer->device.data, transfer->host.data, bytes, upload_.Handle());
      transfer->copied.Record(upload_.Handle());
      compute_.Wait(transfer->copied);
      const Surfel* points = static_cast<const Surfel*>(transfer->device.data);
      run(points, chunk.count);
      transfer->consumed.Record(compute_.Handle());
      transfer->used = true;
    }
  }

 public:
  StreamHandle Handle() const { return compute_.Handle(); }
  void ProjectNearest(const Projection* cameras, const Vec3f* rays, float* nearest, int width,
                      int height, size_t images, const RawBounds* batch_bounds = nullptr) {
    StreamSurfelChunks(batch_bounds, [&](const Surfel* points, uint32_t count) {
      supervision_gpu::ProjectNearest(points, count, images, cameras, rays, nearest, width,
                                      height, compute_.Handle());
    });
  }
  void ProjectNearestWithNormals(const Projection* cameras, const Vec3f* rays, uint64_t* packed,
                                 int width, int height, size_t images,
                                 const RawBounds* batch_bounds = nullptr) {
    StreamSurfelChunks(batch_bounds, [&](const Surfel* points, uint32_t count) {
      supervision_gpu::ProjectNearestWithNormals(points, count, images, cameras, rays, packed,
                                                 width, height, compute_.Handle());
    });
  }
  void Finish() {
    compute_.Synchronize();
    upload_.Synchronize();
    resident_.reset();
    for (auto& slot : transfers_)
      slot.reset();
    if (!file_.empty()) {
      fs::remove(file_);
      file_.clear();
    }
  }
};
fs::path ExtraMask(const SupervisionOptions& options, const std::string& name) {
  return options.mask_dir / fs::u8path(name + ".png");
}
fs::path StaticMaskPath(const fs::path& masks, uint32_t image) {
  return masks / (std::to_string(image) + ".png");
}
struct SupervisionMasks {
  Image static_mask;
  Image allowed;
  Image full_mask;
};
struct FootprintSpan {
  int start = 0;
  int end = 0;
};
std::vector<FootprintSpan> BuildFootprintOrSpans(int src_n, int dst_n) {
  std::vector<FootprintSpan> spans(static_cast<size_t>(dst_n));
  const double scale = double(src_n) / double(dst_n);
  if (dst_n < src_n) {
    for (int i = 0; i < dst_n; ++i) {
      const double lo = i * scale;
      const double hi = (i + 1) * scale;
      const int s0 = std::max(0, int(std::floor(lo)));
      const int s1 = std::min(src_n - 1, int(std::ceil(hi)) - 1);
      int first = -1, last = -1;
      for (int s = s0; s <= s1; ++s) {
        const double overlap = std::min(hi, double(s + 1)) - std::max(lo, double(s));
        if (overlap > 0.0) {
          if (first < 0)
            first = s;
          last = s;
        }
      }
      spans[size_t(i)] = first >= 0 ? FootprintSpan{first, last + 1} : FootprintSpan{s0, s0 + 1};
    }
  } else {
    for (int i = 0; i < dst_n; ++i) {
      const double fx = (i + 0.5) * scale - 0.5;
      const int s0 = int(std::floor(fx));
      const double a = fx - s0;
      const int i0 = std::clamp(s0, 0, src_n - 1);
      const int i1 = std::clamp(s0 + 1, 0, src_n - 1);
      if (i1 == i0 + 1) {
        const int first = (float(1.0 - a) > 0.f) ? i0 : i1;
        const int end = (float(a) > 0.f) ? (i1 + 1) : (i0 + 1);
        spans[size_t(i)] = {first, std::max(first + 1, end)};
      } else {
        spans[size_t(i)] = {i0, i0 + 1};
      }
    }
  }
  return spans;
}
struct LinearSpan {
  int i0 = 0, i1 = 0;
  float w0 = 1.0f, w1 = 0.0f;
};
std::vector<LinearSpan> BuildLinearSpans(int src_n, int dst_n) {
  std::vector<LinearSpan> out(static_cast<size_t>(dst_n));
  const double scale = double(src_n) / double(dst_n);
  for (int i = 0; i < dst_n; ++i) {
    const double fx = (i + 0.5) * scale - 0.5;
    const int s0 = int(std::floor(fx));
    const double a = fx - s0;
    const int i0 = std::clamp(s0, 0, src_n - 1);
    const int i1 = std::clamp(s0 + 1, 0, src_n - 1);
    if (i1 == i0 + 1)
      out[size_t(i)] = {i0, i1, float(1.0 - a), float(a)};
    else
      out[size_t(i)] = {i0, i0, 1.0f, 0.0f};
  }
  return out;
}
// Downsamples value_equal mask from src ROI (wx, wy, cw, ch) using separable footprint-OR.
Image DownsampleEqMaskOrRoi(ImageView src, int wx, int wy, int cw, int ch, uint8_t target_val,
                            int dst_w, int dst_h) {
  const auto xs = BuildFootprintOrSpans(cw, dst_w);
  const auto ys = BuildFootprintOrSpans(ch, dst_h);
  std::vector<uint8_t> horiz(size_t(ch) * size_t(dst_w), 0);
  for (int sy = 0; sy < ch; ++sy) {
    const uint8_t* srow = src.Row<uint8_t>(wy + sy) + wx;
    uint8_t* hrow = horiz.data() + size_t(sy) * size_t(dst_w);
    for (int dx = 0; dx < dst_w; ++dx) {
      uint8_t hit = 0;
      for (int sx = xs[size_t(dx)].start; sx < xs[size_t(dx)].end; ++sx) {
        if (srow[sx] == target_val) {
          hit = 255;
          break;
        }
      }
      hrow[dx] = hit;
    }
  }
  Image out = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  for (int dy = 0; dy < dst_h; ++dy) {
    uint8_t* drow = out.Row<uint8_t>(dy);
    const auto yspan = ys[size_t(dy)];
    std::memcpy(drow, horiz.data() + size_t(yspan.start) * size_t(dst_w), size_t(dst_w));
    for (int sy = yspan.start + 1; sy < yspan.end; ++sy) {
      const uint8_t* hrow = horiz.data() + size_t(sy) * size_t(dst_w);
      for (int dx = 0; dx < dst_w; ++dx)
        drow[dx] |= hrow[dx];
    }
  }
  return out;
}
SupervisionMasks BuildStaticAndAllowedMasks(const Scene& scene, const fs::path& masks,
                                            uint32_t image, const Camera& camera,
                                            const SupervisionOptions& options) {
  Image raw = ReadImage(StaticMaskPath(masks, image), ImageReadMode::Gray);
  Image extra;
  if (!options.mask_dir.empty() && fs::exists(ExtraMask(options, scene.images[image].name))) {
    extra = ReadImage(ExtraMask(options, scene.images[image].name), ImageReadMode::Gray);
    if (extra.width != raw.width || extra.height != raw.height)
      throw std::runtime_error("Geometry exclusion mask must match its original image");
  }
  int wx = 0, wy = 0, cw = raw.width, ch = raw.height;
  if (options.crop) {
    const auto& w = (*options.crop)[scene.images[image].camera];
    if (w.x + w.width > raw.width || w.y + w.height > raw.height)
      throw std::runtime_error("Crop window " + w.ToJson().dump() + " lies outside the " +
                               std::to_string(raw.width) + "x" + std::to_string(raw.height) +
                               " static mask of " + scene.images[image].name);
    wx = w.x;
    wy = w.y;
    cw = w.width;
    ch = w.height;
  }
  // A map pixel is valid only when its whole footprint is. The invalid indicator is resampled via
  // exact separable footprint-OR, matching float32 Resize(Area) > 0 bit-for-bit without float buffers.
  const int dst_w = camera.width, dst_h = camera.height;
  const auto xs = BuildFootprintOrSpans(cw, dst_w);
  const auto ys = BuildFootprintOrSpans(ch, dst_h);
  std::vector<uint8_t> horiz(size_t(ch) * size_t(dst_w), 0);
  for (int sy = 0; sy < ch; ++sy) {
    const uint8_t* rrow = raw.Row<uint8_t>(wy + sy) + wx;
    const uint8_t* erow = extra.Empty() ? nullptr : (extra.Row<uint8_t>(wy + sy) + wx);
    uint8_t* hrow = horiz.data() + size_t(sy) * size_t(dst_w);
    for (int dx = 0; dx < dst_w; ++dx) {
      uint8_t bits = 0;
      const auto xspan = xs[size_t(dx)];
      for (int sx = xspan.start; sx < xspan.end; ++sx) {
        const uint8_t rv = rrow[sx];
        if (rv == 0 || (erow && erow[sx] != 255))
          bits |= 1u;
        if (rv == 128)
          bits |= 2u;
        if (bits == 3u)
          break;
      }
      hrow[dx] = bits;
    }
  }
  Image ignore_grid = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  Image sky_grid = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  for (int dy = 0; dy < dst_h; ++dy) {
    const auto yspan = ys[size_t(dy)];
    uint8_t* irow = ignore_grid.Row<uint8_t>(dy);
    uint8_t* srow = sky_grid.Row<uint8_t>(dy);
    const uint8_t* first_h = horiz.data() + size_t(yspan.start) * size_t(dst_w);
    for (int dx = 0; dx < dst_w; ++dx) {
      uint8_t bits = first_h[dx];
      for (int sy = yspan.start + 1; sy < yspan.end && bits != 3u; ++sy)
        bits |= horiz[size_t(sy) * size_t(dst_w) + size_t(dx)];
      irow[dx] = (bits & 1u) ? 255 : 0;
      srow[dx] = (bits & 2u) ? 255 : 0;
    }
  }
  const size_t grid_n = size_t(dst_w) * size_t(dst_h);
  Image static_mask = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  for (size_t i = 0; i < grid_n; ++i)
    static_mask.bytes[i] = (ignore_grid.bytes[i] == 0 && sky_grid.bytes[i] == 0) ? 255 : 0;
  const int ig_k = 2 * options.boundary + 1;
  const Image dilated_ignore =
      Dilate(ignore_grid, ig_k, ig_k, MorphShape::Rect, BorderMode::Constant, 0.0);
  const int sky_boundary = std::min(options.boundary, 1);
  Image dilated_sky = sky_grid;
  if (sky_boundary > 0) {
    const int sky_k = 2 * sky_boundary + 1;
    dilated_sky = Dilate(sky_grid, sky_k, sky_k, MorphShape::Rect, BorderMode::Constant, 0.0);
  }
  Image allowed = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  for (size_t i = 0; i < grid_n; ++i)
    allowed.bytes[i] = (dilated_ignore.bytes[i] == 0 && dilated_sky.bytes[i] == 0) ? 255 : 0;
  Image full_mask = options.crop ? Crop(raw, Rect{wx, wy, cw, ch}) : std::move(raw);
  return {std::move(static_mask), std::move(allowed), std::move(full_mask)};
}
std::pair<uint64_t, uint64_t> CountsOct16(ImageView depth, ImageView normal_oct16) {
  uint64_t depths = 0, normals = 0;
  for (int y = 0; y < depth.height; ++y) {
    const auto* d = depth.Row<uint16_t>(y);
    const auto* n = normal_oct16.Row<uint16_t>(y);
    for (int x = 0; x < depth.width; ++x) {
      const bool has_depth = d[x] != 0;
      const bool has_normal = n[x] != 0;
      if (has_depth && d[x] < MinValidSsiDepth)
        throw std::runtime_error("SSI depth pixel outside [0.02, 1.0] * 65535 range");
      if (has_normal) {
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        if (!DecodeOct16Normal(n[x], nx, ny, nz))
          throw std::runtime_error("Nonunit encoded octahedral normal");
      }
      depths += has_depth;
      normals += has_normal;
    }
  }
  return {depths, normals};
}
std::pair<uint64_t, uint64_t> Counts(ImageView depth, ImageView normal) {
  static const auto squares = [] {
    std::array<double, 256> values;
    for (int v = 0; v < 256; ++v)
      values[v] = std::pow(v / 127.5 - 1, 2);
    return values;
  }();
  uint64_t depths = 0, normals = 0;
  for (int y = 0; y < depth.height; ++y) {
    const auto* d = depth.Row<uint16_t>(y);
    const auto* n = normal.Row<uint8_t>(y);
    for (int x = 0; x < depth.width; ++x, n += 3) {
      const bool has_depth = d[x] != 0;
      const bool has_normal = n[0] || n[1] || n[2];
      if (has_depth && d[x] < MinValidSsiDepth)
        throw std::runtime_error("SSI depth pixel outside [0.02, 1.0] * 65535 range");
      if (has_normal) {
        const double norm = squares[n[0]] + squares[n[1]] + squares[n[2]];
        if (std::abs(norm - 1) > .025)
          throw std::runtime_error("Nonunit encoded normal");
      }
      depths += has_depth;
      normals += has_normal;
    }
  }
  return {depths, normals};
}
// The geometry engine a monocular request was made with.
Json GeometryIdentity(const fs::path& root) {
  const auto manifest = ReadModelManifest(root);
  if (!manifest.at("models").contains("geometry"))
    throw std::runtime_error("Model package missing required component");
  Json id = {{"models", root.u8string()},
             {"engine", FileMetadata(ModelEnginePath(root, "geometry"))},
             {"sha256", manifest.at("models").at("geometry").at("sha256")},
             {"face_size", manifest.at("geometry_size")},
             {"tokens", manifest.at("geometry_tokens")}};
#ifdef GEOSUN_DELIVERY_MODE
  id["manifest"] = FileMetadata(root / "index.dat");
#else
  id["manifest"] = FileMetadata(root / "manifest.json");
  id["source"] = manifest.at("geometry_source");
#endif
  return id;
}
double RayExitObbDistance(const Eigen::Vector3d& c_loc, const Eigen::Vector3d& box_h,
                          const Eigen::Vector3d& d_loc) {
  double t_enter = -std::numeric_limits<double>::infinity();
  double t_exit = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 3; ++k) {
    if (std::abs(d_loc[k]) < 1e-9) {
      if (std::abs(c_loc[k]) > box_h[k])
        return -1.0;
    } else {
      const double inv = 1.0 / d_loc[k];
      double t0 = (-box_h[k] - c_loc[k]) * inv;
      double t1 = (box_h[k] - c_loc[k]) * inv;
      if (t0 > t1)
        std::swap(t0, t1);
      t_enter = std::max(t_enter, t0);
      t_exit = std::min(t_exit, t1);
      if (t_enter > t_exit)
        return -1.0;
    }
  }
  return t_exit > std::max(0.5, t_enter) ? t_exit : -1.0;
}

Image ComputeOutOfBoxGrid(const MonocularLens& lens, const Pose& pose, const Eigen::Vector3d* omega,
                          int axis, const Image& metric_depth, const Image* las_depth,
                          const RoiCropBox& box) {
  const int w = lens.grid.width, h = lens.grid.height;
  if (!box.valid || metric_depth.Empty() || metric_depth.width != w || metric_depth.height != h)
    return {};
  const Eigen::Vector3d box_c = 0.5 * (box.min + box.max);
  const Eigen::Vector3d box_h = 0.5 * (box.max - box.min);
  const double cy = std::cos(box.yaw_rad), sy = std::sin(box.yaw_rad);
  const Eigen::Vector3d dp = pose.Center() - box_c;
  const Eigen::Vector3d c_loc(dp.x() * cy + dp.y() * sy, -dp.x() * sy + dp.y() * cy, dp.z());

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
  Image raw_oob = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 0; y < h; ++y) {
    const float* md_row = metric_depth.Row<float>(y);
    const float* las_row =
        (las_depth && !las_depth->Empty()) ? las_depth->Row<float>(y) : nullptr;
    const float* ray_row = lens.rays.Row<float>(y);
    uint8_t* dst = raw_oob.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      const float md = md_row[x];
      if (!(md > 0.f))
        continue;
      const float* r_cv = ray_row + 3 * x;
      if (r_cv[0] == 0.f && r_cv[1] == 0.f && r_cv[2] == 0.f)
        continue;
      Eigen::Vector3d r_ref(r_cv[0], r_cv[1], r_cv[2]);
      if (rolling) {
        const int line = axis ? y : x;
        r_ref = (r_neg[size_t(line)] * r_ref).normalized();
      }
      const Eigen::Vector3d dw = r_wc * r_ref;
      const Eigen::Vector3d d_loc(dw.x() * cy + dw.y() * sy, -dw.x() * sy + dw.y() * cy, dw.z());
      const double t_exit = RayExitObbDistance(c_loc, box_h, d_loc);
      if (!(t_exit > 0.0))
        continue;
      if (las_row && las_row[x] > 0.f && double(las_row[x]) <= t_exit + OutOfBoxLasMarginM)
        continue;
      if (double(md) > t_exit + OutOfBoxDepthMarginM)
        dst[x] = 255;
    }
  }
  if (int(CountNonZero(raw_oob)) < OutOfBoxMinCompArea)
    return Image::Create(w, h, 1, PixelType::U8, true);
  const ConnectedComponents cc = ConnectedComponentsWithStats(raw_oob, 8);
  Image filtered = Image::Create(w, h, 1, PixelType::U8, true);
  for (size_t i = 0; i < cc.labels.size(); ++i) {
    const int32_t lbl = cc.labels[i];
    if (lbl > 0 && cc.stats[size_t(lbl)].area >= OutOfBoxMinCompArea)
      filtered.bytes[i] = 255;
  }
  return filtered;
}
struct MaskFusionCounts {
  uint64_t sky_promoted = 0;
  uint64_t oob_ignored = 0;
  uint64_t solid_keep = 0;
  uint64_t transition_keep = 0;
  uint64_t total_pixels = 0;
};
Image BuildUpperMogeNoLasGrid(const MonocularLens& lens, const Pose& pose,
                                const Eigen::Vector3d* omega, int axis,
                                const Image& moge_invalid, const Image* las_depth,
                                const Image& full_mask) {
  const int w = lens.grid.width, h = lens.grid.height;
  if (moge_invalid.type != PixelType::U8 || moge_invalid.channels != 1 ||
      moge_invalid.width != w || moge_invalid.height != h)
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Invalid mask differs from supervision grid");
#else
    throw std::runtime_error("MoGe invalid mask differs from supervision grid");
#endif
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
  const Eigen::Matrix3d r_cw = pose.Rotation().toRotationMatrix();
  const Eigen::Vector3d up_cam = r_cw.col(2);
  Image moge_sky_grid = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 0; y < h; ++y) {
    const uint8_t* inv_row = moge_invalid.Row<uint8_t>(y);
    const float* las_row =
        (las_depth && !las_depth->Empty()) ? las_depth->Row<float>(y) : nullptr;
    const float* ray_row = lens.rays.Row<float>(y);
    uint8_t* dst_row = moge_sky_grid.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      if (!inv_row[x])
        continue;
      if (las_row && las_row[x] > 0.f)
        continue;
      const float* r_cv = ray_row + 3 * x;
      if (r_cv[0] == 0.f && r_cv[1] == 0.f && r_cv[2] == 0.f)
        continue;
      Eigen::Vector3d r_ref(r_cv[0], r_cv[1], r_cv[2]);
      if (rolling) {
        const int line = axis ? y : x;
        r_ref = (r_neg[size_t(line)] * r_ref).normalized();
      }
      if (up_cam.dot(r_ref) > MogeSkyMinWorldRayZ)
        dst_row[x] = 255;
    }
  }
  const int full_w = full_mask.width, full_h = full_mask.height;
  const Image ignore_grid = DownsampleEqMaskOrRoi(full_mask, 0, 0, full_w, full_h, 0, w, h);
  const int k_sky = 2 * MogeSkyIgnoreMarginGridPx + 1;
  const Image ignore_rim =
      Dilate(ignore_grid, k_sky, k_sky, MorphShape::Ellipse, BorderMode::Constant, 0.0);
  for (size_t i = 0; i < moge_sky_grid.Pixels(); ++i)
    if (ignore_rim.bytes[i])
      moge_sky_grid.bytes[i] = 0;
  return Erode(moge_sky_grid, 5, 5, MorphShape::Ellipse, BorderMode::Constant, 0.0);
}
Image BuildIndoorSkyIgnoreGrid(const MonocularLens& lens, const Pose& pose,
                               const Eigen::Vector3d* omega, int axis,
                               const Image& moge_invalid, const Image* las_depth,
                               const Image& full_mask) {
  if (full_mask.Empty() || full_mask.type != PixelType::U8 || full_mask.channels != 1 ||
      full_mask.width != lens.source.width || full_mask.height != lens.source.height)
    throw std::runtime_error("Delivered static mask differs from camera dimensions");
  const Image eroded =
      BuildUpperMogeNoLasGrid(lens, pose, omega, axis, moge_invalid, las_depth, full_mask);
  if (int(CountNonZero(eroded)) < OutOfBoxMinCompArea)
    return Image::Create(eroded.width, eroded.height, 1, PixelType::U8, true);
  const ConnectedComponents cc = ConnectedComponentsWithStats(eroded, 8);
  Image filtered = Image::Create(eroded.width, eroded.height, 1, PixelType::U8, true);
  for (size_t i = 0; i < cc.labels.size(); ++i) {
    const int32_t lbl = cc.labels[i];
    if (lbl > 0 && cc.stats[size_t(lbl)].area >= OutOfBoxMinCompArea)
      filtered.bytes[i] = 255;
  }
  return filtered;
}
bool IsDistantNoLasBelowHorizonLocal(const Eigen::Vector3d& c_loc,
                                       const Eigen::Vector3d& box_h, double cy, double sy,
                                       bool has_box, const Eigen::Vector3d& dw,
                                       float raw_las_depth, bool moge_invalid, float metric_depth) {
  if (raw_las_depth > 0.f)
    return false;
  if (!(dw.z() < -0.05 && dw.z() > FarHorizonMinWorldRayZ))
    return false;
  if (moge_invalid || !(metric_depth > 0.f))
    return true;
  if (!has_box)
    return false;
  const Eigen::Vector3d d_loc(dw.x() * cy + dw.y() * sy, -dw.x() * sy + dw.y() * cy, dw.z());
  const double t_exit = RayExitObbDistance(c_loc, box_h, d_loc);
  return t_exit > 0.0 && double(metric_depth) > FarHorizonExitRatio * t_exit &&
         double(metric_depth) > FarHorizonMinDepthM;
}

MaskFusionCounts FuseMogeSkyMask(const MonocularLens& lens, const Pose& pose,
                                 const Eigen::Vector3d* omega, int axis,
                                 const Image& moge_invalid, const Image* las_depth,
                                 const Image* metric_depth, const RoiCropBox* roi_box,
                                 const Image* oob_grid, Image& full_mask,
                                 const fs::path& dst_mask_path) {
  const int w = lens.grid.width, h = lens.grid.height;
  if (full_mask.Empty() || full_mask.type != PixelType::U8 || full_mask.channels != 1 ||
      full_mask.width != lens.source.width || full_mask.height != lens.source.height)
    throw std::runtime_error("Delivered static mask differs from camera dimensions: " +
                             dst_mask_path.u8string());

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

  const Eigen::Matrix3d r_cw = pose.Rotation().toRotationMatrix();
  const Eigen::Vector3d up_cam = r_cw.col(2);
  const int full_w = full_mask.width, full_h = full_mask.height;
  const size_t full_n = full_mask.Pixels();
  const Image moge_sky_eroded =
      BuildUpperMogeNoLasGrid(lens, pose, omega, axis, moge_invalid, las_depth, full_mask);
  const bool apply_moge = CountNonZero(moge_sky_eroded) > 0;
  const bool apply_oob = oob_grid && !oob_grid->Empty() && CountNonZero(*oob_grid) > 0;
  uint64_t promoted = 0;
  uint64_t oob_ignored = 0;
  if (apply_moge || apply_oob) {
    std::vector<uint8_t> moge_row_nz(size_t(h), 0), oob_row_nz(size_t(h), 0);
    if (apply_moge) {
      for (int gy = 0; gy < h; ++gy) {
        const uint8_t* r = moge_sky_eroded.Row<uint8_t>(gy);
        for (int gx = 0; gx < w; ++gx)
          if (r[gx]) {
            moge_row_nz[size_t(gy)] = 1;
            break;
          }
      }
    }
    if (apply_oob) {
      for (int gy = 0; gy < h; ++gy) {
        const uint8_t* r = oob_grid->Row<uint8_t>(gy);
        for (int gx = 0; gx < w; ++gx)
          if (r[gx]) {
            oob_row_nz[size_t(gy)] = 1;
            break;
          }
      }
    }
    const auto x_lin = BuildLinearSpans(w, full_w);
    const auto y_lin = BuildLinearSpans(h, full_h);
    auto eval_lin_u8 = [&](const Image& grid, const LinearSpan& ys, const LinearSpan& xs) -> uint8_t {
      const uint8_t* r0 = grid.Row<uint8_t>(ys.i0);
      const uint8_t* r1 = grid.Row<uint8_t>(ys.i1);
      const float h0 = xs.w0 * float(r0[xs.i0]) + xs.w1 * float(r0[xs.i1]);
      const float h1 = xs.w0 * float(r1[xs.i0]) + xs.w1 * float(r1[xs.i1]);
      return uint8_t(std::clamp(int(ys.w0 * h0 + ys.w1 * h1 + 0.5f), 0, 255));
    };
    for (int y = 0; y < full_h; ++y) {
      const auto& ys = y_lin[size_t(y)];
      const bool row_moge =
          apply_moge && (moge_row_nz[size_t(ys.i0)] != 0 || moge_row_nz[size_t(ys.i1)] != 0);
      const bool row_oob =
          apply_oob && (oob_row_nz[size_t(ys.i0)] != 0 || oob_row_nz[size_t(ys.i1)] != 0);
      if (!row_moge && !row_oob)
        continue;
      uint8_t* row = full_mask.Row<uint8_t>(y);
      for (int x = 0; x < full_w; ++x) {
        if (row[x] != 255)
          continue;
        const auto& xs = x_lin[size_t(x)];
        if (row_moge && eval_lin_u8(moge_sky_eroded, ys, xs) >= 128) {
          row[x] = 128;
          ++promoted;
        } else if (row_oob && eval_lin_u8(*oob_grid, ys, xs) >= 128) {
          row[x] = 0;
          ++oob_ignored;
        }
      }
    }
  }

  const Image las_solid = BuildLasSolidGrid(
      las_depth, metric_depth, moge_invalid,
      0.5 * (lens.grid.params[0] + lens.grid.params[1]));

  const bool has_box = roi_box && roi_box->valid;
  const Eigen::Vector3d box_h =
      has_box ? Eigen::Vector3d(0.5 * (roi_box->max - roi_box->min)) : Eigen::Vector3d::Zero();
  const double box_cy = has_box ? std::cos(roi_box->yaw_rad) : 1.0;
  const double box_sy = has_box ? std::sin(roi_box->yaw_rad) : 0.0;
  Eigen::Vector3d box_c_loc = Eigen::Vector3d::Zero();
  if (has_box) {
    const Eigen::Vector3d dp = pose.Center() - 0.5 * (roi_box->min + roi_box->max);
    box_c_loc = Eigen::Vector3d(dp.x() * box_cy + dp.y() * box_sy,
                                -dp.x() * box_sy + dp.y() * box_cy, dp.z());
  }
  const Eigen::Matrix3d r_wc = r_cw.transpose();
  const bool has_raw_las_map = las_depth && !las_depth->Empty();
  const bool has_md_map =
      metric_depth && !metric_depth->Empty() && metric_depth->width == w && metric_depth->height == h;

  Image solid_grid = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 0; y < h; ++y) {
    const uint8_t* las_row = las_solid.Row<uint8_t>(y);
    const float* raw_las_row = has_raw_las_map ? las_depth->Row<float>(y) : nullptr;
    const float* md_row = has_md_map ? metric_depth->Row<float>(y) : nullptr;
    const uint8_t* inv_row = moge_invalid.Row<uint8_t>(y);
    const float* ray_row = lens.rays.Row<float>(y);
    uint8_t* dst_row = solid_grid.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      bool is_solid = las_row[x] != 0;
      if (!is_solid) {
        const float* r_cv = ray_row + 3 * x;
        if (r_cv[0] != 0.f || r_cv[1] != 0.f || r_cv[2] != 0.f) {
          Eigen::Vector3d r_ref(r_cv[0], r_cv[1], r_cv[2]);
          if (rolling) {
            const int line = axis ? y : x;
            r_ref = (r_neg[size_t(line)] * r_ref).normalized();
          }
          const double ray_z = up_cam.dot(r_ref);
          if (ray_z < -0.05) {
            bool far_nolas_horizon = false;
            if (ray_z > FarHorizonMinWorldRayZ && !(raw_las_row && raw_las_row[x] > 0.f)) {
              const Eigen::Vector3d dw = r_wc * r_ref;
              far_nolas_horizon = IsDistantNoLasBelowHorizonLocal(
                  box_c_loc, box_h, box_cy, box_sy, has_box, dw,
                  raw_las_row ? raw_las_row[x] : 0.f, inv_row[x] != 0,
                  md_row ? md_row[x] : 0.f);
            }
            if (!far_nolas_horizon)
              is_solid = true;
          }
        }
      }
      if (is_solid)
        dst_row[x] = 255;
    }
  }

  // Compute sky_grid AFTER MoGe sky promotion so newly promoted sky pixels expand the solid-band rim.
  const Image sky_grid = DownsampleEqMaskOrRoi(full_mask, 0, 0, full_w, full_h, 128, w, h);
  const Image sky_dilated = Dilate(sky_grid, 5, 5, MorphShape::Ellipse, BorderMode::Constant, 0.0);
  const bool has_oob = oob_grid && !oob_grid->Empty();
  for (size_t i = 0; i < solid_grid.Pixels(); ++i) {
    if (sky_dilated.bytes[i] || (has_oob && oob_grid->bytes[i]))
      solid_grid.bytes[i] = 0;
  }

  const double sx_scale = double(w) / double(full_w);
  const double sy_scale = double(h) / double(full_h);
  std::vector<int> near_sx(static_cast<size_t>(full_w));
  for (int x = 0; x < full_w; ++x)
    near_sx[size_t(x)] = std::min(int(std::floor(x * sx_scale)), w - 1);
  uint64_t solid_keep = 0;
  uint64_t transition_keep = 0;
  for (int y = 0; y < full_h; ++y) {
    const int sy = std::min(int(std::floor(y * sy_scale)), h - 1);
    const uint8_t* solid_row = solid_grid.Row<uint8_t>(sy);
    uint8_t* row = full_mask.Row<uint8_t>(y);
    for (int x = 0; x < full_w; ++x) {
      if (row[x] == 255) {
        if (solid_row[near_sx[size_t(x)]] == 0) {
          row[x] = 192;
          ++transition_keep;
        } else {
          ++solid_keep;
        }
      }
    }
  }

  if (!dst_mask_path.empty())
    WriteImage(dst_mask_path, full_mask, 1);
  return {promoted, oob_ignored, solid_keep, transition_keep, uint64_t(full_n)};
}

struct WrittenSupervision {
  uint32_t id;
  Json row;
  std::vector<uint8_t> packed_chunk;
  std::vector<uint16_t> mono_depth_320;
  uint64_t sky_promoted_pixels = 0;
  uint64_t oob_ignored_pixels = 0;
  uint64_t solid_keep_pixels = 0;
  uint64_t transition_keep_pixels = 0;
  uint64_t sky_total_pixels = 0;
  uint64_t four_band_mask_pixels = 0;
};

// Conservative edge-safe downsample of anchored metric_depth onto the 320px grid for PLY
// visibility carving: stores min valid depth per block (avoiding over-carving object silhouettes)
// and marks in-domain dynamic/rig ignore blocks (full_mask < 128, excluding OOB/sky) with
// MonoDepth320Cache::kDynamicIgnoreSentinel.
std::vector<uint16_t> BuildMonoDepth320Frame(const MonocularLens& lens, const Image& metric_depth,
                                             const Image& full_mask, const Image& oob_grid,
                                             const Image& indoor_sky_grid, int mw, int mh) {
  if (mw <= 0 || mh <= 0 || metric_depth.Empty() || metric_depth.type != PixelType::F32)
    return {};
  const int w = metric_depth.width, h = metric_depth.height;
  const int fw = full_mask.width, fh = full_mask.height;
  const bool has_mask = !full_mask.Empty() && fw > 0 && fh > 0;
  const bool has_oob = !oob_grid.Empty() && oob_grid.width == w && oob_grid.height == h;
  const bool has_isky =
      !indoor_sky_grid.Empty() && indoor_sky_grid.width == w && indoor_sky_grid.height == h;
  const float* rays_ptr = lens.rays.Data<float>();
  std::vector<uint16_t> out(size_t(mw) * size_t(mh), 0u);
  for (int oy = 0; oy < mh; ++oy) {
    const int sy0 = std::clamp(int(std::floor(double(oy) * double(h) / double(mh))), 0, h - 1);
    const int sy1 = std::clamp(
        std::max(sy0 + 1, int(std::ceil(double(oy + 1) * double(h) / double(mh)))), sy0 + 1, h);
    for (int ox = 0; ox < mw; ++ox) {
      const int sx0 = std::clamp(int(std::floor(double(ox) * double(w) / double(mw))), 0, w - 1);
      const int sx1 = std::clamp(
          std::max(sx0 + 1, int(std::ceil(double(ox + 1) * double(w) / double(mw)))), sx0 + 1, w);
      int total = 0, valid = 0, dyn_ignore = 0;
      float min_d = std::numeric_limits<float>::infinity();
      for (int y = sy0; y < sy1; ++y) {
        const float* md_row = metric_depth.Row<float>(y);
        const uint8_t* oob_row = has_oob ? oob_grid.Row<uint8_t>(y) : nullptr;
        const uint8_t* isky_row = has_isky ? indoor_sky_grid.Row<uint8_t>(y) : nullptr;
        const int my = has_mask ? std::clamp(int((double(y) + 0.5) * double(fh) / double(h)), 0, fh - 1) : 0;
        const uint8_t* fm_row = has_mask ? full_mask.Row<uint8_t>(my) : nullptr;
        const size_t rbase = size_t(y) * size_t(w);
        for (int x = sx0; x < sx1; ++x) {
          ++total;
          const float d = md_row[x];
          if (std::isfinite(d) && d > 0.05f) {
            ++valid;
            if (d < min_d)
              min_d = d;
          } else if (fm_row && !(oob_row && oob_row[x]) && !(isky_row && isky_row[x])) {
            const float* rp = rays_ptr + 3 * (rbase + size_t(x));
            if (rp[0] != 0.f || rp[1] != 0.f || rp[2] != 0.f) {
              const int mx = std::clamp(int((double(x) + 0.5) * double(fw) / double(w)), 0, fw - 1);
              if (fm_row[mx] < 128u)
                ++dyn_ignore;
            }
          }
        }
      }
      uint16_t code = 0u;
      if (valid > 0 && valid * 2 >= total && std::isfinite(min_d) && min_d > 0.05f) {
        code = uint16_t(std::clamp(std::lround(double(min_d) * double(MonoDepth320Cache::kDepthScale)),
                                   1L, 65534L));
      } else if (dyn_ignore > 0 && dyn_ignore * 2 >= total) {
        code = MonoDepth320Cache::kDynamicIgnoreSentinel;
      }
      out[size_t(oy) * size_t(mw) + size_t(ox)] = code;
    }
  }
  return out;
}

class SupervisionWritePool {
 public:
  SupervisionWritePool(int workers, size_t max_pending)
      : max_pending_(std::max<size_t>(1, max_pending)) {
    const int n = std::max(1, workers);
    threads_.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
      threads_.emplace_back([this] { Loop(); });
  }
  ~SupervisionWritePool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : threads_)
      if (t.joinable())
        t.join();
  }
  template <class Fn, class Consume>
  void Enqueue(Fn&& fn, Consume&& consume) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_space_.wait(lock, [&] {
      return in_flight_ < max_pending_ || !completed_.empty() || err_ != nullptr;
    });
    DrainLocked(lock, consume);
    if (in_flight_ >= max_pending_) {
      cv_space_.wait(lock, [&] {
        return in_flight_ < max_pending_ || !completed_.empty() || err_ != nullptr;
      });
      DrainLocked(lock, consume);
    }
    queue_.emplace_back(std::forward<Fn>(fn));
    ++in_flight_;
    lock.unlock();
    cv_work_.notify_one();
  }
  template <class Consume>
  void DrainAll(Consume&& consume) {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
      DrainLocked(lock, consume);
      if (in_flight_ == 0)
        break;
      cv_done_.wait(lock, [&] { return !completed_.empty() || in_flight_ == 0 || err_ != nullptr; });
    }
  }

 private:
  template <class Consume>
  void DrainLocked(std::unique_lock<std::mutex>& lock, Consume&& consume) {
    if (err_) {
      auto ex = err_;
      err_ = nullptr;
      lock.unlock();
      std::rethrow_exception(ex);
    }
    if (completed_.empty())
      return;
    std::deque<WrittenSupervision> ready;
    ready.swap(completed_);
    lock.unlock();
    for (auto& item : ready)
      consume(std::move(item));
    lock.lock();
  }
  void Loop() {
    for (;;) {
      std::function<WrittenSupervision()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_work_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_ && queue_.empty())
          return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      try {
        WrittenSupervision res = task();
        std::lock_guard<std::mutex> lock(mu_);
        completed_.push_back(std::move(res));
        --in_flight_;
      } catch (...) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!err_)
          err_ = std::current_exception();
        --in_flight_;
      }
      cv_space_.notify_all();
      cv_done_.notify_all();
    }
  }
  size_t max_pending_;
  std::mutex mu_;
  std::condition_variable cv_work_, cv_space_, cv_done_;
  std::deque<std::function<WrittenSupervision()>> queue_;
  std::deque<WrittenSupervision> completed_;
  std::vector<std::thread> threads_;
  size_t in_flight_ = 0;
  bool stopping_ = false;
  std::exception_ptr err_;
};
}  // namespace
uint64_t ApplyIndoorOutOfBoxGridToMask(const Image& ignore_grid, Image& full_mask) {
  if (full_mask.Empty() || full_mask.type != PixelType::U8 || full_mask.channels != 1)
    throw std::runtime_error("Delivered static mask must be 1-channel uint8");
  if (ignore_grid.Empty() || CountNonZero(ignore_grid) == 0)
    return 0;
  if (ignore_grid.type != PixelType::U8 || ignore_grid.channels != 1)
    throw std::runtime_error("Out-of-box ignore grid must be 1-channel uint8");
  const int w = ignore_grid.width, h = ignore_grid.height;
  const int full_w = full_mask.width, full_h = full_mask.height;
  const auto x_lin = BuildLinearSpans(w, full_w);
  const auto y_lin = BuildLinearSpans(h, full_h);
  uint64_t oob_ignored = 0;
  for (int y = 0; y < full_h; ++y) {
    uint8_t* row = full_mask.Row<uint8_t>(y);
    const auto& ys = y_lin[size_t(y)];
    const uint8_t* r0 = ignore_grid.Row<uint8_t>(ys.i0);
    const uint8_t* r1 = ignore_grid.Row<uint8_t>(ys.i1);
    for (int x = 0; x < full_w; ++x) {
      if (row[x] != 255)
        continue;
      const auto& xs = x_lin[size_t(x)];
      const float h0 = xs.w0 * float(r0[xs.i0]) + xs.w1 * float(r0[xs.i1]);
      const float h1 = xs.w0 * float(r1[xs.i0]) + xs.w1 * float(r1[xs.i1]);
      if (uint8_t(std::clamp(int(ys.w0 * h0 + ys.w1 * h1 + 0.5f), 0, 255)) >= 128) {
        row[x] = 0;
        ++oob_ignored;
      }
    }
  }
  return oob_ignored;
}
void ApplySupervisionIgnoreMasksAndRequantize(MogeSsiResult& ssi, const Image& oob_grid,
                                              const Image& indoor_sky_grid) {
  bool zeroed_any_depth = false;
  const auto zero_supervision_where = [&](const Image& mask_grid) {
    if (mask_grid.Empty() || CountNonZero(mask_grid) == 0)
      return;
    uint16_t* dp_u16 = ssi.depth_u16.Data<uint16_t>();
    float* md_f32 = ssi.metric_depth.Empty() ? nullptr : ssi.metric_depth.Data<float>();
    uint16_t* np_oct = ssi.normal_oct16.Data<uint16_t>();
    uint8_t* np_u8 = ssi.normal_rgb.Empty() ? nullptr : ssi.normal_rgb.Data<uint8_t>();
    const size_t grid_n = mask_grid.Pixels();
    for (size_t k = 0; k < grid_n; ++k) {
      if (mask_grid.bytes[k]) {
        if (dp_u16[k] != 0)
          zeroed_any_depth = true;
        dp_u16[k] = 0;
        if (md_f32)
          md_f32[k] = 0.0f;
        np_oct[k] = 0;
        if (np_u8) {
          np_u8[3 * k] = 0;
          np_u8[3 * k + 1] = 0;
          np_u8[3 * k + 2] = 0;
        }
      }
    }
  };
  zero_supervision_where(oob_grid);
  zero_supervision_where(indoor_sky_grid);
  if (zeroed_any_depth && !ssi.metric_depth.Empty()) {
    uint16_t* dp_u16 = ssi.depth_u16.Data<uint16_t>();
    const float* md = ssi.metric_depth.Data<float>();
    const size_t grid_n = ssi.depth_u16.Pixels();
    std::vector<double> kept_depths;
    kept_depths.reserve(grid_n);
    for (size_t k = 0; k < grid_n; ++k) {
      if (dp_u16[k] != 0 && std::isfinite(md[k]) && md[k] > 0.05f)
        kept_depths.push_back(double(md[k]));
    }
    if (!kept_depths.empty()) {
      auto q_at = [&](double q) -> double {
        const size_t idx = std::min(kept_depths.size() - 1,
                                    size_t(std::floor(q * double(kept_depths.size() - 1))));
        std::nth_element(kept_depths.begin(), kept_depths.begin() + ptrdiff_t(idx),
                         kept_depths.end());
        return kept_depths[idx];
      };
      const double min_d = std::max(0.05, q_at(0.001));
      const double max_d = std::max(min_d + 1e-3, q_at(0.999));
      const double denom = std::max(max_d - min_d, 1e-6);
      ssi.min_distance = min_d;
      ssi.max_distance = max_d;
      ssi.report["min_distance_m"] = min_d;
      ssi.report["max_distance_m"] = max_d;
      for (size_t k = 0; k < grid_n; ++k) {
        if (dp_u16[k] != 0 && std::isfinite(md[k]) && md[k] > 0.05f) {
          const double clamped = std::clamp(double(md[k]), min_d, max_d);
          const double normalized = 0.02 + 0.98 * ((clamped - min_d) / denom);
          dp_u16[k] = uint16_t(std::clamp(std::lround(normalized * 65535.0), 1311L, 65535L));
        }
      }
    } else {
      ssi.min_distance = 0.0;
      ssi.max_distance = 0.0;
      ssi.report["min_distance_m"] = 0.0;
      ssi.report["max_distance_m"] = 0.0;
    }
  }
}
bool IsDistantNoLasBelowHorizon(const Pose& pose, const Eigen::Vector3d& world_ray,
                                  float raw_las_depth, bool moge_invalid, float metric_depth,
                                  const RoiCropBox* roi_box) {
  const bool has_box = roi_box && roi_box->valid;
  if (!has_box) {
    return IsDistantNoLasBelowHorizonLocal(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 1.0,
                                             0.0, false, world_ray, raw_las_depth, moge_invalid,
                                             metric_depth);
  }
  const Eigen::Vector3d box_h = 0.5 * (roi_box->max - roi_box->min);
  const double box_cy = std::cos(roi_box->yaw_rad), box_sy = std::sin(roi_box->yaw_rad);
  const Eigen::Vector3d dp = pose.Center() - 0.5 * (roi_box->min + roi_box->max);
  const Eigen::Vector3d c_loc(dp.x() * box_cy + dp.y() * box_sy,
                              -dp.x() * box_sy + dp.y() * box_cy, dp.z());
  return IsDistantNoLasBelowHorizonLocal(c_loc, box_h, box_cy, box_sy, true, world_ray,
                                           raw_las_depth, moge_invalid, metric_depth);
}
Image BuildLasSolidGrid(const Image* las_depth, const Image* metric_depth,
                        const Image& moge_invalid, double focal_px) {
  const bool has_las = las_depth && !las_depth->Empty();
  const bool has_md = metric_depth && !metric_depth->Empty();
  const bool has_inv = !moge_invalid.Empty();
  if (has_las && (las_depth->type != PixelType::F32 || las_depth->channels != 1))
    throw std::runtime_error("BuildLasSolidGrid: las_depth must be 1-channel F32");
  if (has_md && (metric_depth->type != PixelType::F32 || metric_depth->channels != 1))
    throw std::runtime_error("BuildLasSolidGrid: metric_depth must be 1-channel F32");
  if (has_inv && (moge_invalid.type != PixelType::U8 || moge_invalid.channels != 1))
    throw std::runtime_error("BuildLasSolidGrid: moge_invalid must be 1-channel U8");

  const int w = has_las ? las_depth->width : (has_md ? metric_depth->width : moge_invalid.width);
  const int h = has_las ? las_depth->height : (has_md ? metric_depth->height : moge_invalid.height);
  if (w <= 0 || h <= 0)
    return Image();
  if (has_md && (metric_depth->width != w || metric_depth->height != h))
    throw std::runtime_error("BuildLasSolidGrid: metric_depth dimensions mismatch");
  if (has_inv && (moge_invalid.width != w || moge_invalid.height != h))
    throw std::runtime_error("BuildLasSolidGrid: moge_invalid dimensions mismatch");

  Image las_cont = Image::Create(w, h, 1, PixelType::U8, true);
  if (has_las) {
    for (int y = 1; y + 1 < h; ++y) {
      const float* row_prev = las_depth->Row<float>(y - 1);
      const float* row_curr = las_depth->Row<float>(y);
      const float* row_next = las_depth->Row<float>(y + 1);
      uint8_t* dst_row = las_cont.Row<uint8_t>(y);
      for (int x = 1; x + 1 < w; ++x) {
        const float d = row_curr[x];
        if (!(d > 0.f) || !std::isfinite(d))
          continue;
        const float tol = std::max(0.15f * d, 0.25f);
        const float* rows[3] = {row_prev, row_curr, row_next};
        bool continuous = true;
        for (int dy = 0; dy < 3 && continuous; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 1 && dx == 0)
              continue;
            const float dn = rows[dy][x + dx];
            if (!(dn > 0.f) || !std::isfinite(dn) || std::abs(dn - d) > tol) {
              continuous = false;
              break;
            }
          }
        }
        if (continuous)
          dst_row[x] = 255;
      }
    }
  }
  Image solid = Erode(las_cont, 5, 5, MorphShape::Ellipse, BorderMode::Constant, 0.0);

  if (!has_las || !has_md)
    return solid;

  // 1) Aligned metric_depth smoothness in 3x3, then erode 3x3 to keep a 2-grid-pixel safety margin
  //    from every foreground/background depth step, pole, wire, and foliage silhouette.
  Image md_smooth = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 1; y + 1 < h; ++y) {
    const float* md_prev = metric_depth->Row<float>(y - 1);
    const float* md_curr = metric_depth->Row<float>(y);
    const float* md_next = metric_depth->Row<float>(y + 1);
    const uint8_t* inv_prev = has_inv ? moge_invalid.Row<uint8_t>(y - 1) : nullptr;
    const uint8_t* inv_curr = has_inv ? moge_invalid.Row<uint8_t>(y) : nullptr;
    const uint8_t* inv_next = has_inv ? moge_invalid.Row<uint8_t>(y + 1) : nullptr;
    uint8_t* dst_row = md_smooth.Row<uint8_t>(y);
    for (int x = 1; x + 1 < w; ++x) {
      if (inv_curr && inv_curr[x])
        continue;
      const float d = md_curr[x];
      if (!(d > 0.f) || !std::isfinite(d))
        continue;
      const float tol = std::max(0.08f * d, 0.10f);
      const float* m_rows[3] = {md_prev, md_curr, md_next};
      const uint8_t* i_rows[3] = {inv_prev, inv_curr, inv_next};
      bool smooth = true;
      for (int dy = 0; dy < 3 && smooth; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dy == 1 && dx == 0)
            continue;
          if (i_rows[dy] && i_rows[dy][x + dx]) {
            smooth = false;
            break;
          }
          const float dn = m_rows[dy][x + dx];
          if (!(dn > 0.f) || !std::isfinite(dn) || std::abs(dn - d) > tol) {
            smooth = false;
            break;
          }
        }
      }
      if (smooth)
        dst_row[x] = 255;
    }
  }
  const Image md_smooth_eroded =
      Erode(md_smooth, 3, 3, MorphShape::Rect, BorderMode::Constant, 0.0);

  // 2) Integral image of depth-consistent LAS hits (|las - md| <= max(0.12 * md, 0.15 m)).
  //    Rejects missing-LAS glass panes, behind-glass laser bleed-through, and no-LAS far buildings.
  const size_t sat_w = size_t(w + 1);
  std::vector<int32_t> sat(size_t(h + 1) * sat_w, 0);
  for (int y = 0; y < h; ++y) {
    const float* las_row = las_depth->Row<float>(y);
    const float* md_row = metric_depth->Row<float>(y);
    const uint8_t* inv_row = has_inv ? moge_invalid.Row<uint8_t>(y) : nullptr;
    const int32_t* prev_sat = sat.data() + size_t(y) * sat_w;
    int32_t* curr_sat = sat.data() + size_t(y + 1) * sat_w;
    int32_t row_sum = 0;
    for (int x = 0; x < w; ++x) {
      int32_t hit = 0;
      if (!(inv_row && inv_row[x])) {
        const float ld = las_row[x];
        const float md = md_row[x];
        if (ld > 0.f && md > 0.f && std::isfinite(ld) && std::isfinite(md) &&
            std::abs(ld - md) <= std::max(0.12f * md, 0.15f)) {
          hit = 1;
        }
      }
      row_sum += hit;
      curr_sat[size_t(x + 1)] = prev_sat[size_t(x + 1)] + row_sum;
    }
  }

  auto box_sum = [&](int x0, int y0, int x1, int y1) -> int32_t {
    const int cx0 = std::clamp(x0, 0, w);
    const int cy0 = std::clamp(y0, 0, h);
    const int cx1 = std::clamp(x1, 0, w);
    const int cy1 = std::clamp(y1, 0, h);
    if (cx1 <= cx0 || cy1 <= cy0)
      return 0;
    return sat[size_t(cy1) * sat_w + size_t(cx1)] - sat[size_t(cy0) * sat_w + size_t(cx1)] -
           sat[size_t(cy1) * sat_w + size_t(cx0)] + sat[size_t(cy0) * sat_w + size_t(cx0)];
  };

  // 3) Distance-adaptive strictly-disjoint 4-quadrant LAS enclosure (physical radius 4.5 cm,
  //    clamped to [2, 8] px): excludes center row y and column x so thin 1-2 px wires/poles and
  //    wall-to-glass border pixels cannot double-count hits into opposite quadrants, while
  //    area-scaled min_q blocks isolated dust hits on glass panes.
  const double f_eff = (std::isfinite(focal_px) && focal_px > 0.0)
                           ? focal_px
                           : (0.3125 * double(std::max(w, h)));
  for (int y = 0; y < h; ++y) {
    const uint8_t* sm_row = md_smooth_eroded.Row<uint8_t>(y);
    const float* md_row = metric_depth->Row<float>(y);
    uint8_t* dst_row = solid.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      if (dst_row[x] != 0 || sm_row[x] == 0)
        continue;
      const double d = std::max(double(md_row[x]), 0.25);
      const int r = int(std::lround(std::clamp(0.045 * f_eff / d, 2.0, 8.0)));
      const int min_q = (r <= 3) ? 1 : std::max(2, (r * r) / 16);
      const int q_nw = box_sum(x - r, y - r, x, y);
      if (q_nw < min_q)
        continue;
      const int q_ne = box_sum(x + 1, y - r, x + r + 1, y);
      if (q_ne < min_q)
        continue;
      const int q_sw = box_sum(x - r, y + 1, x, y + r + 1);
      if (q_sw < min_q)
        continue;
      const int q_se = box_sum(x + 1, y + 1, x + r + 1, y + r + 1);
      if (q_se < min_q)
        continue;
      const int tot = box_sum(x - r, y - r, x + r + 1, y + r + 1);
      const int bw = std::min(w, x + r + 1) - std::max(0, x - r);
      const int bh = std::min(h, y + r + 1) - std::max(0, y - r);
      if (tot * 5 >= bw * bh)
        dst_row[x] = 255;
    }
  }
  return solid;
}
Camera MapCamera(const Camera& source, int max_size) {
  auto camera = source;
  const double scale = std::min(1., double(max_size) / std::max(source.width, source.height));
  camera.width = std::max(1, int(std::lround(source.width * scale)));
  camera.height = std::max(1, int(std::lround(source.height * scale)));
  for (int i = 0; i < 4; ++i)
    camera.params[i] *= i % 2 ? double(camera.height) / source.height
                              : double(camera.width) / source.width;
  return camera;
}
size_t LasResidentBudgetBytes(int cache_mb, size_t free_bytes) {
  if (cache_mb <= 0)
    return 0;
  size_t limit = std::min(size_t(cache_mb) * 1024 * 1024, free_bytes / 4);
  if (cache_mb >= 4096 && free_bytes > (size_t(3) << 30)) {
    const size_t adaptive = std::min(free_bytes * 60 / 100, free_bytes - (size_t(3) << 30));
    limit = std::max(limit, adaptive);
  }
  return limit;
}
LasSlabPlan EvaluateLasSlabPlan(size_t free_bytes, uint64_t max_bin, bool has_resident) {
  LasSlabPlan plan;
  plan.capacity = std::min(MaxSlabPoints, free_bytes / 2 / SlabPointBytes);
  plan.own_capacity = plan.capacity * 3 / 4;
  plan.keep_resident =
      has_resident && free_bytes >= (size_t(2) << 30) && max_bin <= plan.own_capacity;
  return plan;
}
namespace {
int Ctz64(uint64_t x) noexcept {
#ifdef _MSC_VER
  unsigned long idx = 0;
  _BitScanForward64(&idx, x);
  return int(idx);
#else
  return __builtin_ctzll(x);
#endif
}
int PopCount64(uint64_t x) noexcept {
#ifdef _MSC_VER
  return int(__popcnt64(x));
#else
  return __builtin_popcountll(x);
#endif
}
}  // namespace
void PackLasProjectionRecord(const uint16_t* depth_mm, const uint32_t* normals, size_t n,
                             std::vector<uint8_t>& out) {
  if (n > size_t(std::numeric_limits<uint32_t>::max()))
    throw std::runtime_error("LAS projection record exceeds 32-bit pixel count");
  const size_t n_words = (n + 63) / 64;
  const size_t header_bytes = 8 + 2 * n_words * sizeof(uint64_t);
  out.resize(header_bytes);
  if (header_bytes)
    std::memset(out.data(), 0, header_bytes);
  auto* depth_bits = reinterpret_cast<uint64_t*>(out.data() + 8);
  auto* normal_bits = depth_bits + n_words;
  uint32_t n_depths = 0;
  uint32_t n_normals = 0;
  for (size_t w = 0; w < n_words; ++w) {
    const size_t base = w * 64;
    const size_t cnt = std::min<size_t>(64, n - base);
    uint64_t db = 0;
    uint64_t nb = 0;
    for (size_t b = 0; b < cnt; ++b) {
      if (depth_mm[base + b] != 0) {
        db |= uint64_t(1) << b;
        ++n_depths;
      }
      if (normals[base + b] != 0) {
        nb |= uint64_t(1) << b;
        ++n_normals;
      }
    }
    std::memcpy(depth_bits + w, &db, sizeof(uint64_t));
    std::memcpy(normal_bits + w, &nb, sizeof(uint64_t));
  }
  std::memcpy(out.data(), &n_depths, sizeof(uint32_t));
  std::memcpy(out.data() + 4, &n_normals, sizeof(uint32_t));
  const size_t total_bytes =
      header_bytes + size_t(n_depths) * sizeof(uint16_t) + size_t(n_normals) * sizeof(uint32_t);
  out.resize(total_bytes);
  uint8_t* dst_d = out.data() + header_bytes;
  uint8_t* dst_n = dst_d + size_t(n_depths) * sizeof(uint16_t);
  size_t di = 0;
  size_t ni = 0;
  for (size_t w = 0; w < n_words; ++w) {
    const size_t base = w * 64;
    uint64_t db = 0;
    uint64_t nb = 0;
    std::memcpy(&db, out.data() + 8 + w * sizeof(uint64_t), sizeof(uint64_t));
    std::memcpy(&nb, out.data() + 8 + (n_words + w) * sizeof(uint64_t), sizeof(uint64_t));
    while (db) {
      const int bit = Ctz64(db);
      std::memcpy(dst_d + di * sizeof(uint16_t), &depth_mm[base + size_t(bit)], sizeof(uint16_t));
      ++di;
      db &= db - 1;
    }
    while (nb) {
      const int bit = Ctz64(nb);
      std::memcpy(dst_n + ni * sizeof(uint32_t), &normals[base + size_t(bit)], sizeof(uint32_t));
      ++ni;
      nb &= nb - 1;
    }
  }
}
void UnpackLasProjectionRecord(const uint8_t* data, size_t bytes, size_t n, float* depth_m_out,
                               uint32_t* normals_out) {
  const size_t n_words = (n + 63) / 64;
  const size_t header_bytes = 8 + 2 * n_words * sizeof(uint64_t);
  if (bytes < header_bytes || (!data && bytes > 0))
    throw std::runtime_error("Truncated temporary LAS projection cache");
  if (n > 0) {
    std::fill(depth_m_out, depth_m_out + n, 0.0f);
    std::memset(normals_out, 0, n * sizeof(uint32_t));
  }
  if (n == 0) {
    if (bytes != 8)
      throw std::runtime_error("Corrupt empty temporary LAS projection record");
    uint32_t n_depths = 0, n_normals = 0;
    std::memcpy(&n_depths, data, sizeof(uint32_t));
    std::memcpy(&n_normals, data + 4, sizeof(uint32_t));
    if (n_depths != 0 || n_normals != 0)
      throw std::runtime_error("Corrupt empty temporary LAS projection counts");
    return;
  }
  uint32_t n_depths = 0, n_normals = 0;
  std::memcpy(&n_depths, data, sizeof(uint32_t));
  std::memcpy(&n_normals, data + 4, sizeof(uint32_t));
  const uint64_t expected_bytes = uint64_t(header_bytes) +
                                  uint64_t(n_depths) * sizeof(uint16_t) +
                                  uint64_t(n_normals) * sizeof(uint32_t);
  if (uint64_t(bytes) != expected_bytes)
    throw std::runtime_error("Corrupt temporary LAS projection record size");
  const uint64_t tail_mask =
      (n & 63) == 0 ? std::numeric_limits<uint64_t>::max() : ((uint64_t(1) << (n & 63)) - 1);
  uint64_t bit_depths = 0, bit_normals = 0;
  for (size_t w = 0; w < n_words; ++w) {
    uint64_t db = 0, nb = 0;
    std::memcpy(&db, data + 8 + w * sizeof(uint64_t), sizeof(uint64_t));
    std::memcpy(&nb, data + 8 + (n_words + w) * sizeof(uint64_t), sizeof(uint64_t));
    if (w + 1 == n_words && ((db & ~tail_mask) != 0 || (nb & ~tail_mask) != 0))
      throw std::runtime_error("Corrupt temporary LAS projection trailing bitmask");
    bit_depths += uint64_t(PopCount64(db));
    bit_normals += uint64_t(PopCount64(nb));
  }
  if (bit_depths != n_depths || bit_normals != n_normals)
    throw std::runtime_error("Corrupt temporary LAS projection bitmask counts");
  const uint8_t* src_d = data + header_bytes;
  const uint8_t* src_n = src_d + size_t(n_depths) * sizeof(uint16_t);
  size_t di = 0;
  size_t ni = 0;
  for (size_t w = 0; w < n_words; ++w) {
    const size_t base = w * 64;
    uint64_t db = 0, nb = 0;
    std::memcpy(&db, data + 8 + w * sizeof(uint64_t), sizeof(uint64_t));
    std::memcpy(&nb, data + 8 + (n_words + w) * sizeof(uint64_t), sizeof(uint64_t));
    while (db) {
      const int bit = Ctz64(db);
      uint16_t raw_d = 0;
      std::memcpy(&raw_d, src_d + di * sizeof(uint16_t), sizeof(uint16_t));
      depth_m_out[base + size_t(bit)] = float(raw_d) * 0.001f;
      ++di;
      db &= db - 1;
    }
    while (nb) {
      const int bit = Ctz64(nb);
      uint32_t code = 0;
      std::memcpy(&code, src_n + ni * sizeof(uint32_t), sizeof(uint32_t));
      normals_out[base + size_t(bit)] = code;
      ++ni;
      nb &= nb - 1;
    }
  }
}
Image DownsampleMaskAnyOr(ImageView mask, int dst_w, int dst_h) {
  if (mask.Empty() || mask.channels != 1 || mask.type != PixelType::U8 || dst_w <= 0 || dst_h <= 0)
    throw std::runtime_error("Invalid arguments for DownsampleMaskAnyOr");
  const auto xs = BuildFootprintOrSpans(mask.width, dst_w);
  const auto ys = BuildFootprintOrSpans(mask.height, dst_h);
  std::vector<uint8_t> horiz(size_t(mask.height) * size_t(dst_w), 0);
  for (int sy = 0; sy < mask.height; ++sy) {
    const uint8_t* srow = mask.Row<uint8_t>(sy);
    uint8_t* hrow = horiz.data() + size_t(sy) * size_t(dst_w);
    for (int dx = 0; dx < dst_w; ++dx) {
      uint8_t hit = 0;
      for (int sx = xs[size_t(dx)].start; sx < xs[size_t(dx)].end; ++sx) {
        if (srow[sx]) {
          hit = 255;
          break;
        }
      }
      hrow[dx] = hit;
    }
  }
  Image out = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  for (int dy = 0; dy < dst_h; ++dy) {
    uint8_t* drow = out.Row<uint8_t>(dy);
    const auto yspan = ys[size_t(dy)];
    std::memcpy(drow, horiz.data() + size_t(yspan.start) * size_t(dst_w), size_t(dst_w));
    for (int sy = yspan.start + 1; sy < yspan.end; ++sy) {
      const uint8_t* hrow = horiz.data() + size_t(sy) * size_t(dst_w);
      for (int dx = 0; dx < dst_w; ++dx)
        drow[dx] |= hrow[dx];
    }
  }
  return out;
}
SupervisionOptions ParseSupervisionOptions(const Arguments& args) {
  SupervisionOptions options;
  options.enabled = args.Get("--no-las-supervision") != "true";
  options.static_masks = args.Get("--no-static-masks") != "true";
  options.max_size = args.Integer("--supervision-max-size", 1024);
  options.boundary = args.Integer("--supervision-boundary", 4);
  options.cache_mb = args.Integer("--supervision-cache-mb", 4096);
  if (!args.Get("--supervision-mask-dir").empty())
    options.mask_dir = args.Path("--supervision-mask-dir");
  if (options.max_size < 128 || options.max_size > 4096 || options.boundary > 32)
    throw std::runtime_error("Supervision max size must be 128-4096 and boundary 1-32 pixels");
  if (options.cache_mb < 1 || options.cache_mb > 8192)
    throw std::runtime_error("Supervision cache budget must be 1-8192 MiB");
  if (!options.enabled &&
      (args.values.count("--supervision-max-size") || args.values.count("--supervision-boundary") ||
       args.values.count("--supervision-cache-mb") || !options.mask_dir.empty() ||
       args.values.count("--supervision-models")))
    throw std::runtime_error("Supervision options cannot be used with --no-las-supervision");
  if (!options.mask_dir.empty() && !fs::is_directory(options.mask_dir))
    throw std::runtime_error("Geometry exclusion mask directory does not exist");
  if (!options.enabled)
    return options;
  if (!args.Get("--supervision-models").empty())
    options.geometry_models = args.Path("--supervision-models");
  return options;
}
void ResolveSupervisionModels(SupervisionOptions& options, const fs::path& package) {
  if (!options.enabled)
    return;
  // Without --supervision-models, the model package of the reconstruction.
  if (options.geometry_models.empty())
    options.geometry_models = package;
  if (!ReadModelManifest(options.geometry_models).at("models").contains("geometry"))
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Invalid model package");
#else
    throw std::runtime_error(
        "Supervision needs the geometry engine: " + options.geometry_models.u8string() +
        "; prepare it with run.ps1 prepare-models or pass --supervision-models");
#endif
}
Json SupervisionRequest(const Scene& scene, const Reconstruction& model, const fs::path& masks_dir,
                        const SupervisionOptions& options, bool rolling) {
  if (!options.enabled)
    return nullptr;
  Json masks = Json::object(), static_masks = Json::object();
  for (const auto& image : scene.images) {
    if (!model.images[image.id].registered)
      continue;
    static_masks[image.name] = FileMetadata(StaticMaskPath(masks_dir, image.id));
    if (!options.mask_dir.empty() && fs::exists(ExtraMask(options, image.name)))
      masks[image.name] = FileMetadata(ExtraMask(options, image.name));
  }
  Json request = {{"source", SupervisionSource},
                  {"depth_source", DepthSource},
                  {"depth_alignment", DepthAlignment},
                  {"normal_source", NormalSource},
                  {"normal_alignment", NormalAlignment},
                  {"photo_input", PhotoInput},
                  {"max_size", options.max_size},
                  {"boundary_pixels", options.boundary},
                  {"sky_boundary_pixels", std::min(options.boundary, 1)},
                  {"exclusion_mask_dir", options.mask_dir.u8string()},
                  {"las_file", FileMetadata(scene.las)},
                  {"static_masks", static_masks},
                  {"exclusion_masks", masks},
                  {"rolling_shutter", rolling},
                  {"geometry", GeometryIdentity(options.geometry_models)}};
  if (options.crop)
    request["crop_windows"] = {(*options.crop)[0].ToJson(), (*options.crop)[1].ToJson()};
  if (options.fuse_moge_sky) {
    request["moge_sky_fusion"] = {{"enabled", true},
                                  {"version", MogeSkyFusionVersion},
                                  {"min_world_ray_z", MogeSkyMinWorldRayZ},
                                  {"ignore_margin_grid_px", MogeSkyIgnoreMarginGridPx}};
  }
  if (options.ignore_out_of_box) {
    request["out_of_box_ignore"] = {{"enabled", true},
                                    {"version", OutOfBoxIgnoreVersion},
                                    {"las_margin_m", OutOfBoxLasMarginM},
                                    {"depth_margin_m", OutOfBoxDepthMarginM},
                                    {"min_comp_area", OutOfBoxMinCompArea}};
  }
  return request;
}
namespace {
Projection MakeProjection(const LasHeader& header, const Reconstruction& model,
                          const ShutterMotion* motion, uint32_t id, uint32_t cid,
                          const Camera& camera) {
  Projection p{};
  const auto& pose = model.images[id].pose;
  // Fold origin + ref_raw*scale in double before float conversion so GPU projection is camera-relative.
  const Eigen::Vector3d center_file = WorkingToFile(header, pose.Center());
  Eigen::Vector3d ref_vec = Eigen::Vector3d::Zero();
  for (int k = 0; k < 3; ++k) {
    const double raw_f = (center_file[k] - header.origin[k]) / header.scale[k];
    const double rounded = std::isfinite(raw_f) ? std::round(raw_f) : 0.0;
    const int64_t r64 = static_cast<int64_t>(std::clamp(
        rounded, double(std::numeric_limits<int32_t>::lowest() + 1),
        double(std::numeric_limits<int32_t>::max())));
    p.ref_raw[k] = static_cast<int32_t>(r64);
    ref_vec[k] = static_cast<double>(r64) * header.scale[k];
  }
  const Eigen::Matrix3d frame = header.frame.scale * header.frame.rotation.toRotationMatrix(),
                        rotation = pose.Rotation().toRotationMatrix() * frame;
  const Eigen::Vector3d translation =
      pose.Rotation().toRotationMatrix() *
          (frame * (header.origin + ref_vec) + header.frame.translation) +
      pose.Translation();
  for (int r = 0; r < 3; ++r) {
    p.translation[r] = float(translation[r]);
    p.scales[r] = float(header.scale[r]);
    for (int c = 0; c < 3; ++c)
      p.rotation[r * 3 + c] = float(rotation(r, c));
  }
  for (int i = 0; i < 8; ++i)
    p.params[i] = float(camera.params[i]);
  const double cos_max = std::cos(MaxTheta) - 1e-6;
  if (motion) {
    const Eigen::Vector3d moved = motion->readout[cid] * motion->velocity[id];
    for (int k = 0; k < 3; ++k) {
      p.motion[k] = float(motion->rotation[id][k]);
      p.motion[3 + k] = float(moved[k]);
    }
    p.rolling = 1;
    p.axis = motion->axis;
    const double t2 = (Pi / 2) * (Pi / 2);
    const double max_radial = (Pi / 2) * (1 + std::abs(camera.params[4]) * t2 +
                                          std::abs(camera.params[5]) * t2 * t2 +
                                          std::abs(camera.params[6]) * t2 * t2 * t2 +
                                          std::abs(camera.params[7]) * t2 * t2 * t2 * t2);
    const double axis_size = motion->axis ? camera.height : camera.width;
    const double axis_focal = std::abs(camera.params[motion->axis ? 1 : 0]);
    const double axis_center = camera.params[motion->axis ? 3 : 2];
    const double max_s = (std::abs(axis_center - .5 * axis_size) + axis_focal * max_radial) /
                             std::max(1., axis_size) +
                         .5;
    const double shift = max_s * moved.norm();
    const double rot = max_s * motion->rotation[id].norm();
    p.max_q2 = float(std::pow(MaxDepth + shift + 1e-3, 2));
    p.min_qz_slope = float(std::max(0., cos_max - rot - 1e-5));
    p.qz_slack = float((1. + cos_max + rot) * shift + 1e-3);
  } else {
    p.max_q2 = float((MaxDepth + 1e-3) * (MaxDepth + 1e-3));
    p.min_qz_slope = float(std::max(0., cos_max - 1e-5));
    p.qz_slack = 0.f;
  }
  return p;
}
std::vector<Vec3f> BuildCameraRays(const Camera& camera) {
  const int w = camera.width, h = camera.height, size = w * h;
  std::vector<Vec3f> ray_host(size);
  const double valid_radius = camera.Radius();
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const double dx = (x + .5 - camera.params[2]) / camera.params[0],
                   dy = (y + .5 - camera.params[3]) / camera.params[1];
      const Eigen::Vector3d ray = dx * dx + dy * dy <= valid_radius * valid_radius
                                      ? camera.Ray({x + .5, y + .5})
                                      : Eigen::Vector3d::Zero();
      ray_host[size_t(y) * w + x] = Vec3f{float(ray.x()), float(ray.y()), float(ray.z())};
    }
  return ray_host;
}
}  // namespace
struct LasSurfelCache::Implementation : LasPointCache {
  using LasPointCache::LasPointCache;
};
LasSurfelCache::LasSurfelCache(const fs::path& las, const LasHeader& header, const fs::path& scratch,
                               int cache_mb, const Reconstruction* model, bool save_rgb,
                               std::promise<std::shared_ptr<const LasReachData>>* reach_promise)
    : impl_(std::make_unique<Implementation>(las, header, scratch, cache_mb, model, save_rgb,
                                             reach_promise)) {}
LasSurfelCache::~LasSurfelCache() = default;
void LasSurfelCache::Finish() { impl_->Finish(); }
std::shared_ptr<const LasReachData> LasSurfelCache::ReachData() const {
  return impl_->ReachData();
}
void ProjectLasDepths(LasSurfelCache& cache, const LasHeader& header, const Reconstruction& model,
                      const ShutterMotion* motion, int max_size,
                      const std::function<void(uint32_t, Image&&)>& consume) {
  auto& points = cache.Impl();
  const auto stream = points.Handle();
  for (uint32_t cid = 0; cid < model.cameras.size(); ++cid) {
    std::vector<uint32_t> images;
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered && model.images[i].camera == cid)
        images.push_back(i);
    if (images.empty())
      continue;
    const auto camera = MapCamera(model.cameras[cid], max_size);
    const int w = camera.width, h = camera.height, size = w * h;
    const size_t pixel_bytes = size_t(size) * sizeof(float);
    const auto mem = QueryDeviceMemory();
    const size_t budget =
        std::min<size_t>(DepthBudget, std::max<size_t>(pixel_bytes, mem.free_bytes / 4));
    const size_t batch = std::min<size_t>(
        images.size(), std::min<size_t>(160, std::max<size_t>(1, budget / pixel_bytes)));
    const auto ray_host = BuildCameraRays(camera);
    DeviceBuffer nearest(batch * pixel_bytes), cameras(batch * sizeof(Projection)),
        rays(size_t(size) * sizeof(Vec3f));
    CopyH2DAsync(rays.data, ray_host.data(), rays.bytes, stream);
    std::array<HostBuffer, 2> pinned{HostBuffer(pixel_bytes), HostBuffer(pixel_bytes)};
    std::array<ComputeEvent, 2> events;
    struct StreamSyncGuard {
      StreamHandle stream;
      ~StreamSyncGuard() {
        try {
          SynchronizeStream(stream);
        } catch (...) {
        }
      }
    } sync_guard{stream};
    for (size_t first = 0; first < images.size(); first += batch) {
      const size_t count = std::min(batch, images.size() - first);
      std::vector<Projection> projection(count);
      for (size_t j = 0; j < count; ++j)
        projection[j] = MakeProjection(header, model, motion, images[first + j], cid, camera);
      CopyH2DAsync(cameras.data, projection.data(), count * sizeof(Projection), stream);
      MemsetDeviceAsync(nearest.data, 0x7f, count * size * sizeof(float), stream);
      const auto batch_bounds =
          BatchReachBounds(header, model, motion, images, first, count, cid);
      points.ProjectNearest(static_cast<const Projection*>(cameras.data),
                            static_cast<const Vec3f*>(rays.data),
                            static_cast<float*>(nearest.data), w, h, count, &batch_bounds);
      ResolveNearest(static_cast<float*>(nearest.data), count * size_t(size), stream);
      for (size_t j = 0; j < count; ++j) {
        const size_t slot = j & 1;
        CopyD2HAsync(pinned[slot].data,
                     static_cast<const float*>(nearest.data) + j * size_t(size), pixel_bytes,
                     stream);
        events[slot].Record(stream);
        if (j > 0) {
          const size_t prev = (j - 1) & 1;
          events[prev].Synchronize();
          Image result = Image::Create(w, h, 1, PixelType::F32, false);
          std::memcpy(result.bytes.data(), pinned[prev].data, pixel_bytes);
          consume(images[first + j - 1], std::move(result));
        }
      }
      if (count > 0) {
        const size_t last = (count - 1) & 1;
        events[last].Synchronize();
        Image result = Image::Create(w, h, 1, PixelType::F32, false);
        std::memcpy(result.bytes.data(), pinned[last].data, pixel_bytes);
        consume(images[first + count - 1], std::move(result));
      }
    }
  }
  SynchronizeStream(stream);
}
namespace {
void ProjectLasDepthsAndNormals(
    LasSurfelCache& cache, const LasHeader& header, const Reconstruction& model,
    const ShutterMotion* motion, int max_size,
    const std::function<void(uint32_t, int, int, const uint16_t*, const uint32_t*)>& consume) {
  auto& points = cache.Impl();
  const auto stream = points.Handle();
  for (uint32_t cid = 0; cid < model.cameras.size(); ++cid) {
    std::vector<uint32_t> images;
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered && model.images[i].camera == cid)
        images.push_back(i);
    if (images.empty())
      continue;
    const auto camera = MapCamera(model.cameras[cid], max_size);
    const int w = camera.width, h = camera.height, size = w * h;
    const auto mem = QueryDeviceMemory();
    const size_t budget = std::min<size_t>(
        size_t(2) * 1024 * 1024 * 1024,
        std::max<size_t>(size_t(size) * sizeof(uint64_t), mem.free_bytes / 4));
    const size_t batch = std::min<size_t>(
        images.size(),
        std::min<size_t>(160, std::max<size_t>(1, budget / (size_t(size) * sizeof(uint64_t)))));
    const auto ray_host = BuildCameraRays(camera);
    DeviceBuffer packed(batch * size_t(size) * sizeof(uint64_t)),
        cameras(batch * sizeof(Projection)), rays(size_t(size) * sizeof(Vec3f)),
        depth_mm(size_t(size) * sizeof(uint16_t)), normals(size_t(size) * sizeof(uint32_t));
    CopyH2DAsync(rays.data, ray_host.data(), rays.bytes, stream);

    constexpr size_t kWriterSlots = 8;
    struct PinnedTransfer {
      HostBuffer depth_mm, normals;
      ComputeEvent ready;
      uint32_t id = 0;
      explicit PinnedTransfer(size_t n)
          : depth_mm(n * sizeof(uint16_t)), normals(n * sizeof(uint32_t)) {}
    };
    std::deque<PinnedTransfer> slots;
    for (size_t s = 0; s < kWriterSlots; ++s)
      slots.emplace_back(static_cast<size_t>(size));
    std::mutex mu;
    std::condition_variable cv_writer, cv_free;
    std::deque<size_t> ready_q, free_q;
    for (size_t s = 0; s < kWriterSlots; ++s)
      free_q.push_back(s);
    bool stopping = false;
    std::exception_ptr writer_err;
    std::thread writer([&] {
      EnsureCudaDeviceOnCurrentThread();
      for (;;) {
        size_t s = 0;
        {
          std::unique_lock<std::mutex> lock(mu);
          cv_writer.wait(lock, [&] { return !ready_q.empty() || stopping; });
          if (ready_q.empty() && stopping)
            return;
          s = ready_q.front();
          ready_q.pop_front();
        }
        try {
          slots[s].ready.Synchronize();
          consume(slots[s].id, w, h, static_cast<const uint16_t*>(slots[s].depth_mm.data),
                  static_cast<const uint32_t*>(slots[s].normals.data));
        } catch (...) {
          std::lock_guard<std::mutex> lock(mu);
          if (!writer_err)
            writer_err = std::current_exception();
        }
        {
          std::lock_guard<std::mutex> lock(mu);
          free_q.push_back(s);
        }
        cv_free.notify_all();
      }
    });
    struct WriterGuard {
      std::mutex& mu;
      std::condition_variable& cv;
      bool& stopping;
      std::thread& t;
      ~WriterGuard() {
        {
          std::lock_guard<std::mutex> lock(mu);
          stopping = true;
        }
        cv.notify_all();
        if (t.joinable())
          t.join();
      }
    } writer_guard{mu, cv_writer, stopping, writer};

    for (size_t first = 0; first < images.size(); first += batch) {
      const size_t count = std::min(batch, images.size() - first);
      std::vector<Projection> projection(count);
      for (size_t j = 0; j < count; ++j)
        projection[j] = MakeProjection(header, model, motion, images[first + j], cid, camera);
      CopyH2DAsync(cameras.data, projection.data(), count * sizeof(Projection), stream);
      MemsetDeviceAsync(packed.data, 0xff, count * size_t(size) * sizeof(uint64_t), stream);
      const auto batch_bounds =
          BatchReachBounds(header, model, motion, images, first, count, cid);
      points.ProjectNearestWithNormals(static_cast<const Projection*>(cameras.data),
                                       static_cast<const Vec3f*>(rays.data),
                                       static_cast<uint64_t*>(packed.data), w, h, count,
                                       &batch_bounds);
      for (size_t j = 0; j < count; ++j) {
        size_t s = 0;
        {
          std::unique_lock<std::mutex> lock(mu);
          cv_free.wait(lock, [&] { return !free_q.empty() || writer_err != nullptr; });
          if (writer_err)
            std::rethrow_exception(writer_err);
          s = free_q.front();
          free_q.pop_front();
        }
        supervision_gpu::ResolveNearestWithNormals(
            static_cast<const uint64_t*>(packed.data) + j * size_t(size),
            static_cast<uint16_t*>(depth_mm.data), static_cast<uint32_t*>(normals.data),
            size_t(size), stream);
        slots[s].id = images[first + j];
        CopyD2HAsync(slots[s].depth_mm.data, depth_mm.data, size_t(size) * sizeof(uint16_t),
                     stream);
        CopyD2HAsync(slots[s].normals.data, normals.data, size_t(size) * sizeof(uint32_t), stream);
        slots[s].ready.Record(stream);
        {
          std::lock_guard<std::mutex> lock(mu);
          ready_q.push_back(s);
        }
        cv_writer.notify_one();
      }
    }
    SynchronizeStream(stream);
    {
      std::unique_lock<std::mutex> lock(mu);
      stopping = true;
    }
    cv_writer.notify_all();
    if (writer.joinable())
      writer.join();
    if (writer_err)
      std::rethrow_exception(writer_err);
  }
  SynchronizeStream(stream);
}
}  // namespace
SupervisionLasProjections PrepareSupervisionLasProjections(
    const Scene& scene, const Reconstruction& model, const fs::path& output,
    const SupervisionOptions& options, const ShutterMotion* motion, LasSurfelCache* surfel_cache,
    bool save_rgb, std::promise<std::shared_ptr<const LasReachData>>* reach_promise) {
  SupervisionLasProjections proj;
  proj.scratch_dir = output / ".las_scratch";
  proj.las_proj_path = proj.scratch_dir / "las_proj.bin";
  proj.records.resize(model.images.size());
  const auto las_started = Clock::now();
  LasHeader header;
  std::unique_ptr<LasSurfelCache> owned_cache;
  LasSurfelCache* active_cache = surfel_cache;
  bool handed_to_cache = false;
  try {
    fs::create_directories(proj.scratch_dir);
    header = ReadSceneLas(scene);
    if (!active_cache) {
      handed_to_cache = true;
      owned_cache = std::make_unique<LasSurfelCache>(scene.las, header, proj.scratch_dir,
                                                     options.cache_mb, &model, save_rgb,
                                                     reach_promise);
      active_cache = owned_cache.get();
    }
  } catch (...) {
    if (!handed_to_cache && !surfel_cache && reach_promise) {
      try {
        reach_promise->set_value(nullptr);
      } catch (...) {
      }
    }
    throw;
  }
  std::vector<char> io_buf(16ULL << 20);
  std::ofstream out;
  out.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
  out.open(proj.las_proj_path, std::ios::binary);
  if (!out)
    throw std::runtime_error("Cannot create temporary LAS projection cache");
  uint64_t offset = 0;
  std::vector<uint8_t> packed_buf;
  ProjectLasDepthsAndNormals(
      *active_cache, header, model, motion, options.max_size,
      [&](uint32_t id, int mw, int mh, const uint16_t* depth_mm, const uint32_t* normals) {
        const size_t n = size_t(mw) * size_t(mh);
        PackLasProjectionRecord(depth_mm, normals, n, packed_buf);
        out.write(reinterpret_cast<const char*>(packed_buf.data()),
                  std::streamsize(packed_buf.size()));
        if (!out)
          throw std::runtime_error("Cannot write temporary LAS projection cache");
        const uint64_t rec_bytes = uint64_t(packed_buf.size());
        proj.records[id] = {offset, rec_bytes, mw, mh, true};
        offset += rec_bytes;
      });
  out.close();
  if (!out)
    throw std::runtime_error("Incomplete temporary LAS projection cache write");
  proj.seconds = Seconds(las_started);
  // Release LAS GPU buffers and temporary files before TensorRT loads the geometry engine.
  active_cache->Finish();
  owned_cache.reset();
  Log("Supervision LAS depths and normals projected in " + std::to_string(proj.seconds) + " s");
  return proj;
}

std::vector<std::vector<SfmDepthAnchor>> BuildVisualSfmDepthAnchors(
    const Reconstruction& visual_model, const Reconstruction& delivery_model, int max_size,
    const ShutterMotion* motion) {
  const size_t num_images = delivery_model.images.size();
  std::vector<std::vector<SfmDepthAnchor>> result(num_images);
  if (num_images == 0 || visual_model.points.empty() ||
      visual_model.images.size() != delivery_model.images.size())
    return result;

  constexpr size_t kMinTrackLen = 3;
  constexpr double kMaxReprojPx = 2.0;
  constexpr double kMaxParallaxCos = 0.9993908270190958;  // cos(2.0 deg)
  constexpr double kMaxSigmaM = 0.035;
  constexpr double kMinViewConsistency = 0.35;
  constexpr double kMaxNeighborDistM = 1.5;
  constexpr uint32_t kMinSharedTracks = 20;
  constexpr double kMinDistM = 0.25;
  constexpr double kMaxDistM = 25.0;
  constexpr double kMinHemisphereCos = 0.50;

  std::vector<Eigen::Vector3d> visual_centers(num_images, Eigen::Vector3d::Zero());
  std::vector<Eigen::Vector3d> delivery_centers(num_images, Eigen::Vector3d::Zero());
  for (size_t i = 0; i < num_images; ++i) {
    if (visual_model.images[i].registered)
      visual_centers[i] = visual_model.images[i].pose.Center();
    if (delivery_model.images[i].registered)
      delivery_centers[i] = delivery_model.images[i].pose.Center();
  }

  struct ValidVisualPoint {
    Eigen::Vector3d xyz;
    Eigen::Vector3d mean_view_dir;
    float weight = 1.f;
  };
  std::vector<ValidVisualPoint> valid_pts;
  valid_pts.reserve(visual_model.points.size() / 2 + 16);
  std::vector<std::vector<uint32_t>> img_direct_pts(num_images);
  std::vector<std::vector<uint32_t>> pt_track_imgs;
  pt_track_imgs.reserve(visual_model.points.size() / 2 + 16);

  std::vector<Eigen::Vector3d> dirs;
  std::vector<uint32_t> uniq_imgs;
  for (const auto& pt : visual_model.points) {
    if (pt.track.size() < kMinTrackLen || !std::isfinite(pt.error) || pt.error < 0.0 ||
        pt.error > kMaxReprojPx || !pt.xyz.allFinite())
      continue;
    dirs.clear();
    uniq_imgs.clear();
    bool positive_ok = true;
    for (const auto& o : pt.track) {
      if (o.image >= num_images || !visual_model.images[o.image].registered) {
        positive_ok = false;
        break;
      }
      const Eigen::Vector3d vc = visual_model.images[o.image].pose.Apply(pt.xyz);
      if (!(vc.z() > 0.05) || !vc.allFinite()) {
        positive_ok = false;
        break;
      }
      const Eigen::Vector3d dv = visual_centers[o.image] - pt.xyz;
      const double len = dv.norm();
      if (!(len > 0.05)) {
        positive_ok = false;
        break;
      }
      dirs.push_back(dv / len);
      uniq_imgs.push_back(o.image);
    }
    if (!positive_ok || dirs.size() < kMinTrackLen)
      continue;

    double min_cos = 1.0;
    for (size_t a = 0; a < dirs.size(); ++a) {
      for (size_t b = a + 1; b < dirs.size(); ++b) {
        min_cos = std::min(min_cos, dirs[a].dot(dirs[b]));
      }
    }
    if (min_cos > kMaxParallaxCos)
      continue;

    const double sigma = FixedCameraPositionSigma(visual_model, pt);
    if (!std::isfinite(sigma) || sigma > kMaxSigmaM)
      continue;

    Eigen::Vector3d v_sum = Eigen::Vector3d::Zero();
    for (const auto& d : dirs)
      v_sum += d;
    const double v_norm = v_sum.norm();
    if (!(v_norm >= kMinViewConsistency * double(dirs.size())))
      continue;

    std::sort(uniq_imgs.begin(), uniq_imgs.end());
    uniq_imgs.erase(std::unique(uniq_imgs.begin(), uniq_imgs.end()), uniq_imgs.end());
    if (uniq_imgs.size() < kMinTrackLen)
      continue;

    const uint32_t vp_idx = uint32_t(valid_pts.size());
    const float w = float(std::clamp(1.0 / (1.0 + sigma / 0.015), 0.25, 1.0));
    valid_pts.push_back({pt.xyz, v_sum / v_norm, w});
    for (const uint32_t im_id : uniq_imgs) {
      if (delivery_model.images[im_id].registered)
        img_direct_pts[im_id].push_back(vp_idx);
    }
    pt_track_imgs.push_back(uniq_imgs);
  }

  if (valid_pts.empty())
    return result;

  // Build nearby covisibility adjacency among registered delivery images (<= 1.5 m, >= 20 shared
  // valid tracks).
  std::vector<std::unordered_map<uint32_t, uint32_t>> shared_counts(num_images);
  constexpr double kMaxNbrDistSq = kMaxNeighborDistM * kMaxNeighborDistM;
  for (const auto& imgs : pt_track_imgs) {
    const size_t n_imgs = imgs.size();
    const size_t k_lim = std::min<size_t>(n_imgs, 32);
    for (size_t a = 0; a < k_lim; ++a) {
      const uint32_t ia = imgs[(n_imgs <= 32) ? a : ((a * n_imgs) / k_lim)];
      if (!delivery_model.images[ia].registered)
        continue;
      for (size_t b = a + 1; b < k_lim; ++b) {
        const uint32_t ib = imgs[(n_imgs <= 32) ? b : ((b * n_imgs) / k_lim)];
        if (!delivery_model.images[ib].registered)
          continue;
        if ((delivery_centers[ia] - delivery_centers[ib]).squaredNorm() > kMaxNbrDistSq)
          continue;
        ++shared_counts[ia][ib];
        ++shared_counts[ib][ia];
      }
    }
  }
  std::vector<std::vector<uint32_t>> neighbors(num_images);
  for (size_t i = 0; i < num_images; ++i) {
    for (const auto& [nbr, cnt] : shared_counts[i]) {
      if (cnt >= kMinSharedTracks)
        neighbors[i].push_back(nbr);
    }
    std::sort(neighbors[i].begin(), neighbors[i].end());
  }
  shared_counts.clear();
  pt_track_imgs.clear();

  // Precompute per-lens supervision grid cameras and valid FOV radii.
  const size_t num_cams = delivery_model.cameras.size();
  std::vector<Camera> grid_cams(num_cams);
  std::vector<double> cam_radii(num_cams, 0.0);
  size_t max_grid_pixels = 0;
  for (size_t cid = 0; cid < num_cams; ++cid) {
    if (delivery_model.cameras[cid].width > 0 && delivery_model.cameras[cid].height > 0) {
      grid_cams[cid] = MapCamera(delivery_model.cameras[cid], max_size);
      cam_radii[cid] = delivery_model.cameras[cid].Radius(FieldOfViewDegrees);
      max_grid_pixels = std::max(
          max_grid_pixels, size_t(grid_cams[cid].width) * size_t(grid_cams[cid].height));
    }
  }
  if (max_grid_pixels == 0)
    return result;

  std::vector<uint32_t> registered_ids;
  registered_ids.reserve(num_images);
  for (uint32_t i = 0; i < num_images; ++i) {
    if (delivery_model.images[i].registered)
      registered_ids.push_back(i);
  }
  if (registered_ids.empty())
    return result;

  const double min_cos_fov = std::cos(0.5 * FieldOfViewDegrees * Pi / 180.0);
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  const size_t num_workers = std::min<size_t>(size_t(workers), registered_ids.size());
  std::atomic<size_t> next_idx{0};
  ParallelFor(num_workers, int(num_workers), 1, [&](size_t) {
    // Reuse one sparse z-buffer and candidate list per worker across all images.
    std::vector<float> zbuf(max_grid_pixels, 0.f);
    std::vector<float> wbuf(max_grid_pixels, 0.f);
    std::vector<uint8_t> direct_buf(max_grid_pixels, 0);
    std::vector<uint32_t> touched;
    std::vector<uint32_t> direct_sorted;
    std::vector<uint32_t> cand;
    touched.reserve(4096);

    while (true) {
      const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= registered_ids.size())
        break;
      const uint32_t im_id = registered_ids[idx];
      const auto& im = delivery_model.images[im_id];
      if (im.camera >= num_cams)
        continue;
      const Camera& cam = delivery_model.cameras[im.camera];
      const Camera& gcam = grid_cams[im.camera];
      if (cam.width <= 0 || cam.height <= 0 || gcam.width <= 0 || gcam.height <= 0)
        continue;

      direct_sorted = img_direct_pts[im_id];
      std::sort(direct_sorted.begin(), direct_sorted.end());
      direct_sorted.erase(std::unique(direct_sorted.begin(), direct_sorted.end()),
                          direct_sorted.end());
      cand = direct_sorted;
      for (const uint32_t nbr : neighbors[im_id]) {
        const auto& nb_pts = img_direct_pts[nbr];
        cand.insert(cand.end(), nb_pts.begin(), nb_pts.end());
      }
      if (cand.empty())
        continue;
      std::sort(cand.begin(), cand.end());
      cand.erase(std::unique(cand.begin(), cand.end()), cand.end());

      const int gw = gcam.width, gh = gcam.height;
      const double sx = double(gw) / double(cam.width);
      const double sy = double(gh) / double(cam.height);
      const double fx = cam.params[0], fy = cam.params[1];
      const double cx = cam.params[2], cy = cam.params[3];
      const double max_r2 = cam_radii[im.camera] * cam_radii[im.camera];
      const Eigen::Vector3d C = delivery_centers[im_id];
      const bool rolling = motion != nullptr;

      for (const uint32_t p_idx : cand) {
        const bool is_direct =
            std::binary_search(direct_sorted.begin(), direct_sorted.end(), p_idx);
        const auto& vp = valid_pts[p_idx];
        const Eigen::Vector3d dv = C - vp.xyz;
        const double d_ref = dv.norm();
        if (d_ref < kMinDistM || d_ref > kMaxDistM)
          continue;
        if ((dv / d_ref).dot(vp.mean_view_dir) < kMinHemisphereCos)
          continue;

        const Eigen::Vector3d v_ref = im.pose.Apply(vp.xyz);
        Eigen::Vector3d vc = v_ref;
        Eigen::Vector2d uv = Eigen::Vector2d::Zero();
        if (rolling) {
          double s = 0.0;
          bool ok = true;
          for (int it = 0; it < 3; ++it) {
            vc = motion->Apply(im_id, im.camera, s, v_ref);
            if (!(vc.z() > 0.02) || !vc.allFinite() || vc.z() < min_cos_fov * vc.norm()) {
              ok = false;
              break;
            }
            uv = cam.Project(vc);
            if (!uv.allFinite()) {
              ok = false;
              break;
            }
            s = std::clamp(motion->Fraction(cam, uv), -0.5, 0.5);
          }
          if (ok) {
            vc = motion->Apply(im_id, im.camera, s, v_ref);
            if (!(vc.z() > 0.02) || !vc.allFinite() || vc.z() < min_cos_fov * vc.norm()) {
              ok = false;
            } else {
              uv = cam.Project(vc);
              if (!uv.allFinite())
                ok = false;
            }
          }
          if (!ok)
            continue;
        } else {
          if (!(vc.z() > 0.02) || !vc.allFinite() || vc.z() < min_cos_fov * vc.norm())
            continue;
          uv = cam.Project(vc);
          if (!uv.allFinite())
            continue;
        }
        if (uv.x() < 0.0 || uv.x() >= double(cam.width) || uv.y() < 0.0 ||
            uv.y() >= double(cam.height))
          continue;
        const double dx_c = (uv.x() - cx) / fx, dy_c = (uv.y() - cy) / fy;
        if (dx_c * dx_c + dy_c * dy_c > max_r2)
          continue;

        const int gx = std::clamp(int(std::floor(uv.x() * sx)), 0, gw - 1);
        const int gy = std::clamp(int(std::floor(uv.y() * sy)), 0, gh - 1);
        const float d_ray = float(vc.norm());
        if (!(d_ray >= float(kMinDistM)) || !(d_ray <= float(kMaxDistM)))
          continue;
        const uint32_t pix = uint32_t(gy * gw + gx);
        if (zbuf[pix] == 0.f) {
          zbuf[pix] = d_ray;
          wbuf[pix] = vp.weight;
          direct_buf[pix] = is_direct ? 1 : 0;
          touched.push_back(pix);
        } else if (is_direct && !direct_buf[pix] && d_ray <= zbuf[pix] * 1.06f + 0.02f) {
          zbuf[pix] = d_ray;
          wbuf[pix] = vp.weight;
          direct_buf[pix] = 1;
        } else if (d_ray < zbuf[pix] &&
                   (is_direct || !direct_buf[pix] || d_ray < zbuf[pix] - 0.02f)) {
          zbuf[pix] = d_ray;
          wbuf[pix] = vp.weight;
          direct_buf[pix] = is_direct ? 1 : 0;
        }
      }

      if (touched.empty())
        continue;
      std::sort(touched.begin(), touched.end());
      auto& out_list = result[im_id];
      out_list.reserve(touched.size());
      for (const uint32_t pix : touched) {
        const int y = int(pix / uint32_t(gw));
        const int x = int(pix % uint32_t(gw));
        const float d = zbuf[pix];
        float mmin = d;
        const int y0 = std::max(0, y - 2), y1 = std::min(gh - 1, y + 2);
        const int x0 = std::max(0, x - 2), x1 = std::min(gw - 1, x + 2);
        for (int yy = y0; yy <= y1; ++yy) {
          const size_t row = size_t(yy) * size_t(gw);
          for (int xx = x0; xx <= x1; ++xx) {
            const float dq = zbuf[row + size_t(xx)];
            if (dq > 0.f && dq < mmin)
              mmin = dq;
          }
        }
        if (d <= mmin * 1.06f + 0.02f)
          out_list.push_back({pix, d, wbuf[pix], direct_buf[pix]});
      }
      for (const uint32_t pix : touched) {
        zbuf[pix] = 0.f;
        wbuf[pix] = 0.f;
        direct_buf[pix] = 0;
      }
      touched.clear();
    }
  });
  return result;
}

Json ExportSupervision(const Scene& scene, const Reconstruction& model, const fs::path& masks_dir,
                       const fs::path& output, const SupervisionOptions& options,
                       const ShutterMotion* motion, LasSurfelCache* surfel_cache,
                       const std::function<std::optional<RoiCropBox>()>& roi_provider,
                       SupervisionLasProjections* precomputed_las,
                       std::optional<Reconstruction> visual_sfm_model,
                       MonoDepth320Cache* mono_depth_out) {
  const auto started = Clock::now();
  const auto request = SupervisionRequest(scene, model, masks_dir, options, motion != nullptr);

  const auto sfm_started = Clock::now();
  auto sfm_anchors_per_image = BuildVisualSfmDepthAnchors(
      visual_sfm_model ? *visual_sfm_model : model, model, options.max_size, motion);
  // Release the pre-cleanup model immediately before MoGe-2 inference and pack writing.
  visual_sfm_model.reset();
#ifndef GEOSUN_DELIVERY_MODE
  size_t total_sfm_anchors = 0;
  for (const auto& v : sfm_anchors_per_image)
    total_sfm_anchors += v.size();
  Log("Supervision visual SfM depth anchors: " + std::to_string(total_sfm_anchors) + " across " +
      std::to_string(model.Registered()) + " images in " + std::to_string(Seconds(sfm_started)) +
      " s");
#else
  (void)sfm_started;
#endif

  std::optional<SupervisionLasProjections> owned_las;
  SupervisionLasProjections* las_proj = precomputed_las;
  if (!las_proj) {
    owned_las.emplace(PrepareSupervisionLasProjections(scene, model, output, options, motion,
                                                       surfel_cache));
    las_proj = &*owned_las;
  }
  const auto& las_records = las_proj->records;
  const fs::path las_proj_path = las_proj->las_proj_path;
  const double las_project_seconds = las_proj->seconds;

  std::once_flag roi_once;
  std::optional<RoiCropBox> lazy_roi_box;
  const bool may_apply_oob = options.ignore_out_of_box && bool(roi_provider);
  auto get_roi = [&]() -> const std::optional<RoiCropBox>& {
    std::call_once(roi_once, [&] {
      if (may_apply_oob)
        lazy_roi_box = roi_provider();
    });
    return lazy_roi_box;
  };

  std::vector<uint32_t> bundle_image_ids(model.images.size(), 0);
  uint32_t next_bundle_image_id = 1;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      bundle_image_ids[i] = next_bundle_image_id++;
  SupervisionPackWriter pack_writer(output / "supervision.pack",
                                    static_cast<uint32_t>(model.Registered()));

  std::vector<Json> rows(model.images.size());
  if (mono_depth_out) {
    mono_depth_out->depth_q.assign(model.images.size(), {});
    for (size_t c = 0; c < 2 && c < model.cameras.size(); ++c) {
      const Camera mcam = MapCamera(model.cameras[c], 320);
      auto& mg = mono_depth_out->grids[c];
      mg.width = mcam.width;
      mg.height = mcam.height;
      mg.crop_x = options.crop ? (*options.crop)[c].x : 0;
      mg.crop_y = options.crop ? (*options.crop)[c].y : 0;
      mg.scale_x = model.cameras[c].width > 0
                       ? double(mcam.width) / double(model.cameras[c].width)
                       : 1.0;
      mg.scale_y = model.cameras[c].height > 0
                       ? double(mcam.height) / double(model.cameras[c].height)
                       : 1.0;
    }
  }
  auto geometry = std::make_unique<Models>(options.geometry_models);
  auto estimator = std::make_unique<MonocularEstimator>(*geometry);
  Json lenses = Json::array();
  uint64_t depth_pixels = 0, normal_pixels = 0;
  uint64_t sky_promoted_pixels = 0, sky_total_pixels = 0, sky_promoted_images = 0;
  uint64_t solid_keep_pixels = 0, transition_keep_pixels = 0;
  uint64_t oob_ignored_pixels = 0, oob_ignored_images = 0;
  uint64_t four_band_mask_pixels = 0;
  size_t done = 0;
  const int write_workers = std::clamp(int(std::thread::hardware_concurrency()) - 4, 4, 16);
  const size_t max_pending_writes = std::max<size_t>(16, size_t(write_workers) * 2);
  SupervisionWritePool write_pool(write_workers, max_pending_writes);
  double estimate_seconds = 0, write_wait_seconds = 0, load_wait_seconds = 0;
  auto consume_written = [&](WrittenSupervision&& written) {
    uint64_t pack_offset = 0;
    uint32_t pack_bytes = 0;
    pack_writer.WriteChunkBytes(written.packed_chunk.data(), written.packed_chunk.size(),
                                pack_offset, pack_bytes);
    std::vector<uint8_t>().swap(written.packed_chunk);
    written.row["pack_offset"] = pack_offset;
    written.row["pack_bytes"] = pack_bytes;
    depth_pixels += written.row.at("depth_pixels").get<uint64_t>();
    normal_pixels += written.row.at("normal_pixels").get<uint64_t>();
    sky_promoted_pixels += written.sky_promoted_pixels;
    oob_ignored_pixels += written.oob_ignored_pixels;
    solid_keep_pixels += written.solid_keep_pixels;
    transition_keep_pixels += written.transition_keep_pixels;
    sky_total_pixels += written.sky_total_pixels;
    four_band_mask_pixels += written.four_band_mask_pixels;
    if (written.sky_promoted_pixels > 0)
      ++sky_promoted_images;
    if (written.oob_ignored_pixels > 0)
      ++oob_ignored_images;
    rows[written.id] = std::move(written.row);
    if (mono_depth_out && !written.mono_depth_320.empty() &&
        written.id < mono_depth_out->depth_q.size()) {
      mono_depth_out->depth_q[written.id] = std::move(written.mono_depth_320);
    }
    ++done;
    if (done % 16 == 0 || done == model.Registered())
      Log("Supervision: " + std::to_string(done) + "/" + std::to_string(model.Registered()) +
          " images, " + std::to_string(Seconds(started)) + " s");
  };
  struct LoadedInput {
    Image allowed;
    Image full_mask;
    int static_pixels = 0;
    Image prefiltered;
    Image las_depth;
    std::vector<uint32_t> las_normal_codes;
  };
  // Lens plans outlive their camera's loop: the CPU blend/write tasks run concurrently.
  std::array<std::optional<MonocularLens>, 2> lens_plans;
  const int load_workers =
      std::clamp(int(std::thread::hardware_concurrency()) / 4, 4, 6);
  for (uint32_t cid = 0; cid < model.cameras.size(); ++cid) {
    std::vector<uint32_t> images;
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered && model.images[i].camera == cid)
        images.push_back(i);
    if (images.empty())
      continue;
    const auto camera = MapCamera(model.cameras[cid], options.max_size);
    const int w = camera.width, h = camera.height;
    auto& lens = lens_plans.at(cid);
    lens = PlanMonocularLens(model.cameras[cid], camera, estimator->FaceSize(), FaceHalfDegrees);
    lenses.push_back({{"camera", cid}, {"plan", lens->ToJson()}});

    struct InputSlot {
      bool ready = false;
      LoadedInput data;
    };
    class BoundedInputLoader {
     public:
      BoundedInputLoader(
          size_t count, size_t max_in_flight, int workers,
          const std::function<LoadedInput(size_t, std::ifstream&, std::vector<uint8_t>&)>& load_fn,
          const fs::path& proj_path)
          : max_in_flight_(std::max<size_t>(1, max_in_flight)), slots_(count) {
        const int n = std::clamp(workers, 1, int(std::max<size_t>(1, count)));
        threads_.reserve(size_t(n));
        for (int t = 0; t < n; ++t) {
          threads_.emplace_back([this, load_fn, proj_path] {
            std::vector<char> las_io(4ULL << 20);
            std::ifstream las_in;
            las_in.rdbuf()->pubsetbuf(las_io.data(), std::streamsize(las_io.size()));
            if (!proj_path.empty())
              las_in.open(proj_path, std::ios::binary);
            std::vector<uint8_t> packed_buf;
            for (;;) {
              size_t idx = 0;
              {
                std::unique_lock<std::mutex> lock(mu_);
                cv_slot_.wait(lock, [&] {
                  return stopping_ || err_ ||
                         (next_fetch_ < slots_.size() && next_fetch_ < next_consume_ + max_in_flight_);
                });
                if (stopping_ || err_ || next_fetch_ >= slots_.size())
                  return;
                idx = next_fetch_++;
              }
              try {
                LoadedInput loaded = load_fn(idx, las_in, packed_buf);
                std::lock_guard<std::mutex> lock(mu_);
                slots_[idx].data = std::move(loaded);
                slots_[idx].ready = true;
              } catch (...) {
                std::lock_guard<std::mutex> lock(mu_);
                if (!err_)
                  err_ = std::current_exception();
              }
              cv_ready_.notify_all();
              cv_slot_.notify_all();
            }
          });
        }
      }
      ~BoundedInputLoader() {
        {
          std::lock_guard<std::mutex> lock(mu_);
          stopping_ = true;
        }
        cv_slot_.notify_all();
        for (auto& t : threads_)
          if (t.joinable())
            t.join();
      }
      LoadedInput Take(size_t idx) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_ready_.wait(lock, [&] { return slots_[idx].ready || err_ != nullptr; });
        if (err_)
          std::rethrow_exception(err_);
        LoadedInput out = std::move(slots_[idx].data);
        slots_[idx] = {};
        next_consume_ = idx + 1;
        lock.unlock();
        cv_slot_.notify_all();
        return out;
      }

     private:
      size_t max_in_flight_;
      std::vector<InputSlot> slots_;
      std::mutex mu_;
      std::condition_variable cv_slot_, cv_ready_;
      size_t next_fetch_ = 0;
      size_t next_consume_ = 0;
      bool stopping_ = false;
      std::exception_ptr err_;
      std::vector<std::thread> threads_;
    };

    const size_t max_in_flight = std::max<size_t>(8, size_t(load_workers) + 2);
    BoundedInputLoader loader(
        images.size(), max_in_flight, load_workers,
        [&](size_t k, std::ifstream& las_in, std::vector<uint8_t>& packed_buf) {
          const uint32_t id = images[k];
          auto masks = BuildStaticAndAllowedMasks(scene, masks_dir, id, camera, options);
          const int static_count = int(CountNonZero(masks.static_mask));
          const fs::path photo_path = output / "images" / fs::u8path(scene.images[id].name);
          Image photo = ReadImage(photo_path, ImageReadMode::ColorRgb);
          if (photo.Empty() || photo.width != model.cameras[cid].width ||
              photo.height != model.cameras[cid].height)
            throw std::runtime_error("Delivered image missing or differs from model camera: " +
                                     scene.images[id].name);
          Image las_depth;
          std::vector<uint32_t> las_normal_codes;
          const auto& rec = las_records[id];
          if (rec.valid) {
            if (rec.width != w || rec.height != h)
              throw std::runtime_error(
                  "Projected LAS dimensions differ from supervision grid");
            if (!las_in.is_open()) {
              las_in.open(las_proj_path, std::ios::binary);
              if (!las_in)
                throw std::runtime_error("Cannot read temporary LAS projection cache");
            }
            las_in.clear();
            las_in.seekg(std::streamoff(rec.offset), std::ios::beg);
            const size_t n = size_t(rec.width) * size_t(rec.height);
            packed_buf.resize(size_t(rec.bytes));
            if (rec.bytes > 0 && !las_in.read(reinterpret_cast<char*>(packed_buf.data()),
                                              std::streamsize(rec.bytes)))
              throw std::runtime_error("Truncated temporary LAS projection cache");
            las_depth = Image::Create(rec.width, rec.height, 1, PixelType::F32, false);
            las_normal_codes.resize(n);
            UnpackLasProjectionRecord(packed_buf.data(), size_t(rec.bytes), n,
                                      las_depth.Data<float>(), las_normal_codes.data());
          }
          return LoadedInput{std::move(masks.allowed), std::move(masks.full_mask), static_count,
                             lens->Prefilter(photo), std::move(las_depth),
                             std::move(las_normal_codes)};
        },
        las_proj_path);

    for (size_t idx = 0; idx < images.size(); ++idx) {
      const uint32_t id = images[idx];
      const auto loading = Clock::now();
      auto loaded = loader.Take(idx);
      load_wait_seconds += Seconds(loading);

      const bool rolling_moge = motion != nullptr;
      const Eigen::Vector3d omega = motion ? motion->rotation[id] : Eigen::Vector3d::Zero();
      const int axis = motion ? motion->axis : 1;
      const auto estimating = Clock::now();
      auto estimates = estimator->Estimate(*lens, loaded.prefiltered, omega, axis, rolling_moge);
      estimate_seconds += Seconds(estimating);

      const MonocularLens* plan = &*lens;
      const auto& name = scene.images[id].name;
      const bool debug_png = options.debug_png;
      const auto dp = output / "depths" / fs::u8path(name + ".png"),
                 np = output / "normals" / fs::u8path(name + ".png");
      const bool fuse_sky = options.fuse_moge_sky;
      const bool preserve_4band = fuse_sky || !options.static_masks;
      const bool write_mask = fuse_sky || options.ignore_out_of_box;
      const auto dst_mask = output / "masks" / fs::u8path(name + ".png");
      const Pose pose = model.images[id].pose;
      const uint32_t bundle_image_id = bundle_image_ids[id];
      if (debug_png) {
        fs::create_directories(dp.parent_path());
        fs::create_directories(np.parent_path());
        if (write_mask)
          fs::create_directories(dst_mask.parent_path());
      }
      const auto waiting = Clock::now();
      write_pool.Enqueue(
          [=, allowed = std::move(loaded.allowed), full_mask = std::move(loaded.full_mask),
           estimates = std::move(estimates), las_depth = std::move(loaded.las_depth),
           las_normal_codes = std::move(loaded.las_normal_codes),
           sfm_anchors = std::move(sfm_anchors_per_image[id]),
           static_pixels = loaded.static_pixels]() mutable {
            const Eigen::Vector3d* omega_ptr = rolling_moge ? &omega : nullptr;
            const Image* las_ptr = las_depth.Empty() ? nullptr : &las_depth;
            const std::vector<uint32_t>* las_norm_ptr =
                las_normal_codes.empty() ? nullptr : &las_normal_codes;
            const std::vector<SfmDepthAnchor>* sfm_ptr =
                sfm_anchors.empty() ? nullptr : &sfm_anchors;
            auto ssi = EncodeMogeSsiMaps(*plan, estimates, allowed, omega_ptr, axis,
                                         las_ptr, las_norm_ptr, write_mask, debug_png, sfm_ptr);
            Image oob_grid;
            const RoiCropBox* roi_ptr = nullptr;
            bool row_apply_oob = false;
            if (may_apply_oob) {
              const auto& rbox = get_roi();
              if (rbox && rbox->valid) {
                row_apply_oob = true;
                roi_ptr = &(*rbox);
                oob_grid = ComputeOutOfBoxGrid(*plan, pose, omega_ptr, axis, ssi.metric_depth,
                                               las_ptr, *rbox);
              }
            }
            Image indoor_sky_grid;
            if (!fuse_sky && write_mask) {
              indoor_sky_grid = BuildIndoorSkyIgnoreGrid(
                  *plan, pose, omega_ptr, axis, ssi.moge_invalid, las_ptr, full_mask);
            }
            ApplySupervisionIgnoreMasksAndRequantize(ssi, oob_grid, indoor_sky_grid);
            std::vector<uint16_t> mono_depth_320;
            if (mono_depth_out && ssi.max_distance > ssi.min_distance && cid < 2) {
              const auto& mg = mono_depth_out->grids[cid];
              mono_depth_320 = BuildMonoDepth320Frame(*plan, ssi.metric_depth, full_mask, oob_grid,
                                                      indoor_sky_grid, mg.width, mg.height);
            }
            const auto valid = CountsOct16(ssi.depth_u16, ssi.normal_oct16);
            uint64_t depth_file_size = 0;
            uint64_t normal_file_size = 0;
            if (debug_png) {
              WriteImage(dp, ssi.depth_u16, 1);
              WriteImage(np, ssi.normal_rgb, 1);
              depth_file_size = fs::file_size(dp);
              normal_file_size = fs::file_size(np);
            }
            Json row = {{"image_index", id},
                        {"name", name},
                        {"width", w},
                        {"height", h},
                        {"depth_size", depth_file_size},
                        {"normal_size", normal_file_size},
                        {"static_pixels", static_pixels},
                        {"depth_pixels", valid.first},
                        {"normal_pixels", valid.second},
                        {"monocular", std::move(ssi.report)}};
            uint64_t sky_promoted = 0, oob_ignored = 0, solid_keep = 0, transition_keep = 0,
                     sky_total = 0;
            if (fuse_sky) {
              const Image* oob_ptr = oob_grid.Empty() ? nullptr : &oob_grid;
              const auto counts =
                  FuseMogeSkyMask(*plan, pose, omega_ptr, axis, ssi.moge_invalid, las_ptr,
                                  &ssi.metric_depth, roi_ptr, oob_ptr, full_mask,
                                  debug_png ? dst_mask : fs::path{});
              sky_promoted = counts.sky_promoted;
              oob_ignored = counts.oob_ignored;
              solid_keep = counts.solid_keep;
              transition_keep = counts.transition_keep;
              sky_total = counts.total_pixels;
              row["moge_sky_promoted_pixels"] = sky_promoted;
              row["solid_keep_pixels"] = solid_keep;
              row["transition_keep_pixels"] = transition_keep;
              if (row_apply_oob)
                row["out_of_box_ignored_pixels"] = oob_ignored;
            } else if (write_mask) {
              Image combined = Image::Create(w, h, 1, PixelType::U8, true);
              const size_t grid_n = combined.Pixels();
              const bool has_oob = !oob_grid.Empty();
              const bool has_sky = !indoor_sky_grid.Empty();
              for (size_t k = 0; k < grid_n; ++k) {
                if ((has_oob && oob_grid.bytes[k]) || (has_sky && indoor_sky_grid.bytes[k]))
                  combined.bytes[k] = 255;
              }
              oob_ignored = ApplyIndoorOutOfBoxGridToMask(combined, full_mask);
              sky_total = uint64_t(full_mask.Pixels());
              if (debug_png)
                WriteImage(dst_mask, full_mask, 1);
              row["out_of_box_ignored_pixels"] = oob_ignored;
            }
            if (full_mask.Empty() || full_mask.width != model.cameras[cid].width ||
                full_mask.height != model.cameras[cid].height) {
              throw std::runtime_error("Full mask dimensions differ from camera for " + name);
            }
            SupervisionChunkData chunk;
            chunk.image_id = bundle_image_id;
            chunk.mask_w = static_cast<uint16_t>(full_mask.width);
            chunk.mask_h = static_cast<uint16_t>(full_mask.height);
            chunk.sup_w = static_cast<uint16_t>(w);
            chunk.sup_h = static_cast<uint16_t>(h);
            chunk.channels = static_cast<uint8_t>(kPackChannelMask | kPackChannelDepth |
                                                  kPackChannelNormal);
            uint64_t row_four_band_mask_pixels = 0;
            if (preserve_4band) {
              const uint8_t* mptr = full_mask.Data<uint8_t>();
              const size_t mn = full_mask.Pixels();
              for (size_t k = 0; k < mn; ++k) {
                const MaskBand band = MaskByteToBand(mptr[k], true);
                if (band == kMaskSky || band == kMaskTransition)
                  ++row_four_band_mask_pixels;
              }
            }
            chunk.mask_packed =
                PackMaskBands2Bit(full_mask.Data<uint8_t>(), full_mask.Pixels(), preserve_4band);
            const size_t sup_pixels = size_t(w) * size_t(h);
            chunk.depth_u16.assign(ssi.depth_u16.Data<uint16_t>(),
                                   ssi.depth_u16.Data<uint16_t>() + sup_pixels);
            chunk.normal_oct16.assign(ssi.normal_oct16.Data<uint16_t>(),
                                      ssi.normal_oct16.Data<uint16_t>() + sup_pixels);
            std::vector<uint8_t> packed_chunk =
                EncodeSupervisionChunk(chunk, kPackCodecByteShuffleZlib1);
            return WrittenSupervision{id,
                                      std::move(row),
                                      std::move(packed_chunk),
                                      std::move(mono_depth_320),
                                      sky_promoted,
                                      oob_ignored,
                                      solid_keep,
                                      transition_keep,
                                      sky_total,
                                      row_four_band_mask_pixels};
          },
          consume_written);
      write_wait_seconds += Seconds(waiting);
    }
  }
  const auto waiting_end = Clock::now();
  write_pool.DrainAll(consume_written);
  pack_writer.Finalize();
  write_wait_seconds += Seconds(waiting_end);
  const auto& final_roi = get_roi();
  const bool apply_oob = may_apply_oob && final_roi && final_roi->valid;
  las_proj->Cleanup();
  const Json geometry_profile = geometry->Profile();
  estimator.reset();
  geometry.reset();

  if (!depth_pixels || !normal_pixels)
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Geometry supervision produced no valid pixels");
#else
    throw std::runtime_error("MoGe-2 SSI supervision has no valid depth or normal pixels");
#endif
  Json images = Json::array();
  for (const auto& row : rows)
    if (!row.is_null())
      images.push_back(row);
  if (request != SupervisionRequest(scene, model, masks_dir, options, motion != nullptr))
    throw std::runtime_error("Static or geometry exclusion masks changed during supervision export");
  Json summary = {{"request", request},
                  {"source", SupervisionSource},
                  {"depth_source", DepthSource},
                  {"depth_alignment", DepthAlignment},
                  {"normal_source", NormalSource},
                  {"normal_alignment", NormalAlignment},
                  {"photo_input", PhotoInput},
                  {"projection", motion ? "rolling_shutter_readout_line" : "global_shutter"},
                  {"depth_format", DepthFormat},
                  {"depth_type", DepthType},
                  {"depth_encoding", "linear_[min_d,max_d]_to_[0.02,1.0]*65535"},
                  {"invalid_depth", 0},
                  {"normal_format", "rgb8_png"},
                  {"normal_frame", NormalFrame},
                  {"normal_encoding", "round(127.5 * (n + 1))"},
                  {"invalid_normal_rgb", {0, 0, 0}},
#ifdef GEOSUN_DELIVERY_MODE
                  {"normal_estimator", motion ? "faces_readout_line" : "faces"},
#else
                  {"normal_estimator", motion ? "moge2_faces_readout_line" : "moge2_faces"},
#endif
                  {"semantic_margin_pixels", options.boundary},
                  {"sky_boundary_pixels", std::min(options.boundary, 1)},
                  {"geometry_model", request.at("geometry")},
                  {"lenses", lenses},
                  {"depth_pixels", depth_pixels},
                  {"normal_pixels", normal_pixels},
                  {"four_band_mask_pixels", four_band_mask_pixels},
                  {"pack_file", "supervision.pack"},
                  {"pack_size_bytes", fs::file_size(output / "supervision.pack")},
                  {"images", images},
                  {"inference", geometry_profile},
                  {"timing",
                   {{"las_project_seconds", las_project_seconds},
                    {"moge_estimate_seconds", estimate_seconds},
                    {"photo_and_mask_wait_seconds", load_wait_seconds},
                    {"result_write_wait_seconds", write_wait_seconds}}},
                  {"seconds", Seconds(started)}};
  if (options.fuse_moge_sky) {
    summary["moge_sky_fusion"] = {
        {"enabled", true},
        {"version", MogeSkyFusionVersion},
        {"min_world_ray_z", MogeSkyMinWorldRayZ},
        {"ignore_margin_grid_px", MogeSkyIgnoreMarginGridPx},
        {"images_promoted", sky_promoted_images},
        {"promoted_pixels", sky_promoted_pixels},
        {"solid_keep_pixels", solid_keep_pixels},
        {"transition_keep_pixels", transition_keep_pixels},
        {"total_pixels", sky_total_pixels},
        {"promoted_ratio",
         sky_total_pixels ? double(sky_promoted_pixels) / double(sky_total_pixels) : 0.0}};
  }
  if (options.ignore_out_of_box) {
    summary["out_of_box_ignore"] = {
        {"enabled", apply_oob || !options.fuse_moge_sky},
        {"version", OutOfBoxIgnoreVersion},
        {"las_margin_m", OutOfBoxLasMarginM},
        {"depth_margin_m", OutOfBoxDepthMarginM},
        {"min_comp_area", OutOfBoxMinCompArea},
        {"images_ignored", oob_ignored_images},
        {"ignored_pixels", oob_ignored_pixels},
        {"total_pixels", sky_total_pixels},
        {"ignored_ratio",
         sky_total_pixels ? double(oob_ignored_pixels) / double(sky_total_pixels) : 0.0}};
  }
  return summary;
}
void CheckSupervision(const fs::path& output, const Reconstruction& model, const Json& photos,
                      const Json& summary) {
  if (summary.value("source", std::string()) != SupervisionSource ||
      summary.value("depth_source", std::string()) != DepthSource ||
      summary.value("normal_source", std::string()) != NormalSource ||
      summary.value("depth_type", std::string()) != DepthType ||
      summary.value("depth_format", std::string()) != DepthFormat ||
      summary.value("normal_format", std::string()) != "rgb8_png" ||
      summary.value("normal_frame", std::string()) != NormalFrame ||
      summary.at("images").size() != photos.size())
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Unexpected supervision output contract");
#else
    throw std::runtime_error("Unexpected MoGe-2 SSI supervision contract");
#endif
  const int check_workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  std::vector<std::pair<uint64_t, uint64_t>> per_image(photos.size(), {0, 0});
  ParallelFor(photos.size(), check_workers, 2, [&](size_t i) {
    const auto& image = photos[i];
    const auto& row = summary.at("images")[i];
    if (row.at("image_index") != image.at("image_index") || row.at("name") != image.at("name"))
      throw std::runtime_error("Supervision image identity differs");
    const auto camera = MapCamera(model.cameras[image.at("camera").get<size_t>()],
                                  summary.at("request").at("max_size"));
    const auto rel = fs::u8path(image.at("name").get<std::string>() + ".png");
    const auto dp = output / "depths" / rel,
               np = output / "normals" / rel;
    if (fs::file_size(dp) != row.at("depth_size").get<uint64_t>() ||
        fs::file_size(np) != row.at("normal_size").get<uint64_t>())
      throw std::runtime_error("Supervision file size differs");
    if (row.at("width") != camera.width || row.at("height") != camera.height)
      throw std::runtime_error("Supervision map dimensions differ");
    const auto depth = ReadImage(dp, ImageReadMode::Unchanged),
               normal = ReadImage(np, ImageReadMode::Unchanged);
    if (depth.type != PixelType::U16 || depth.channels != 1 || normal.type != PixelType::U8 ||
        normal.channels != 3 || depth.width != normal.width || depth.height != normal.height ||
        depth.width != camera.width || depth.height != camera.height)
      throw std::runtime_error("Supervision map dimensions or pixel types differ");
    const auto counts = Counts(depth, normal);
    if (counts.first != row.at("depth_pixels").get<uint64_t>() ||
        counts.second != row.at("normal_pixels").get<uint64_t>())
      throw std::runtime_error("Supervision valid pixel counts differ");
    per_image[i] = counts;
  });
  uint64_t depth_total = 0, normal_total = 0;
  for (const auto& c : per_image) {
    depth_total += c.first;
    normal_total += c.second;
  }
  if (!depth_total || !normal_total || depth_total != summary.at("depth_pixels").get<uint64_t>() ||
      normal_total != summary.at("normal_pixels").get<uint64_t>())
    throw std::runtime_error("Supervision totals differ");
}
}  // namespace geosun
