#include "geometry/supervision.h"
#include "core/hardware_profile.h"
#include "geometry/dynamic_las_filter.h"
#include "geometry/las_warp.h"
#include "core/image_ops.h"
#include "gpu/supervision_kernels.h"
#include "gpu/inference.h"
#include "geometry/monocular.h"
#include "io/las.h"
#include "io/scene_bundle.h"
#include "io/supervision_map.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace geosun {
namespace {
#ifdef GEOSUN_DELIVERY_MODE
constexpr const char* SupervisionSource = "p_ssi";
constexpr const char* DepthSource = "p_depth_v2";
constexpr const char* DepthAlignment = "p_align_v3";
constexpr const char* NormalSource = "p_norm";
constexpr const char* NormalAlignment = "p_nalign_v4";
#else
constexpr const char* SupervisionSource = "ssnet_ssi";
constexpr const char* DepthSource = "las_verified_sparse";
constexpr const char* DepthAlignment = "las_verified_sparse_v1";
constexpr const char* NormalSource = "ssnet_normals";
constexpr const char* NormalAlignment = "las_surfel_robust_v4";
#endif
constexpr const char* PhotoInput = "delivered_images";
constexpr const char* DepthFormat = "gsd_u16_zstd_v1";
constexpr const char* NormalFormat = "gsn_oct16_zstd_v1";
constexpr const char* NormalEncoding = "octahedron_front_negz_u8x2_[0,254]";
constexpr const char* DepthType = "ray_distance";
constexpr const char* NormalFrame = "opencv_camera";
// SSI encoding maps valid [min_d, max_d] linearly onto [0.02, 1.0] * 65535 -> >= 1311.
constexpr uint16_t MinValidSsiDepth = 1311;
constexpr int GeoSkyFusionVersion = 6;
constexpr double GeoSkyMinWorldRayZ = -0.02;
constexpr int GeoSkyIgnoreMarginGridPx = 2;
constexpr double FarHorizonMinWorldRayZ = -0.35;
constexpr double FarHorizonExitRatio = 0.50;
constexpr double FarHorizonMinDepthM = 8.0;
constexpr int OutOfBoxIgnoreVersion = 4;
constexpr int PhotometricBlindVersion = 1;
constexpr int LasVerificationVersion = 2;
constexpr double OutOfBoxLasMarginM = 1.0;
constexpr double OutOfBoxDepthMarginM = 1.5;
constexpr int OutOfBoxMinCompArea = 16;

using namespace supervision_gpu;
constexpr size_t DepthBudget = 1024 * 1024 * 1024;
constexpr size_t PointChunk = 500000;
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
  fs::path scratch_dir_, coordinates_file_, gpstime_file_, file_, surfel_gps_file_;
  std::shared_ptr<const LasReachData> reach_data_;
  double gps_t0_ = 0.0;
  bool has_surfel_gps_ = false;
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
    if (!reach_data_ && !gpstime_file_.empty())
      fs::remove(gpstime_file_, ec);
    if (!file_.empty())
      fs::remove(file_, ec);
    if (!surfel_gps_file_.empty())
      fs::remove(surfel_gps_file_, ec);
    reach_data_.reset();
    if (!scratch_dir_.empty())
      fs::remove(scratch_dir_, ec);
  }
  std::shared_ptr<const LasReachData> ReachData() const { return reach_data_; }
  LasPointCache(const fs::path& las, const LasHeader& header, const fs::path& output, int cache_mb,
                const Reconstruction* model = nullptr, bool save_rgb = false,
                std::promise<std::shared_ptr<const LasReachData>>* reach_promise = nullptr,
                DynamicLasFilter* dynamic_filter = nullptr,
                const LasDriftWarp* drift_warp = nullptr,
                bool retain_gps_for_dynamic_filter = false) {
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
    static_assert(offsetof(Surfel, raw) == 0);
    scratch_dir_ = output;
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
    const bool apply_warp = drift_warp && drift_warp->Active();
    const double warp_pad_m =
        apply_warp ? std::max(1.0, drift_warp->MaxDisplacementBoundM(MaxDepth) + 0.5) : 0.0;
    const double reach_margin = MaxDepth + 2.5 + warp_pad_m;
    const auto reach_bounds = model ? ModelReachBounds(header, *model, reach_margin)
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
    if (apply_warp && header.scale[axis] > 0.0) {
      const double pad = std::ceil(warp_pad_m / header.scale[axis]);
      lower -= pad;
      upper += pad;
    }
    const double bin_width = std::max(1., (upper - lower + 1) / SlabBins);
    std::vector<uint64_t> histogram(SlabBins);
    auto bin = [&](int raw) {
      return std::clamp(int(std::floor((raw - lower) / bin_width)), 0, SlabBins - 1);
    };
    const bool write_rgb = save_rgb && (header.format == 2 || header.format == 3);
    const bool las_has_gps = (header.format == 1 || header.format == 3 || header.format >= 6);
    const bool retain_gps = retain_gps_for_dynamic_filter && !dynamic_filter && las_has_gps;
    const bool temp_gps_for_dyn = (dynamic_filter != nullptr) && las_has_gps;
    const bool write_scan_gps = retain_gps || temp_gps_for_dyn;
    coordinates_file_ = output / "las-coordinates.cache";
    if (retain_gps)
      gpstime_file_ = output / "las-gpstime.cache";
    fs::path temp_dyn_gps_file =
        temp_gps_for_dyn ? (output / "las-dyn-gpstime.cache") : fs::path{};
    struct TempDynGpsGuard {
      fs::path& path;
      ~TempDynGpsGuard() {
        if (!path.empty()) {
          std::error_code ec;
          fs::remove(path, ec);
          path.clear();
        }
      }
    } temp_dyn_gps_guard{temp_dyn_gps_file};
    std::shared_ptr<LasReachData> reach;
    if (save_rgb) {
      reach = std::make_shared<LasReachData>();
      reach->coordinates_file = coordinates_file_;
      if (write_rgb)
        reach->rgb_file = output / "las-rgb.cache";
      if (retain_gps) {
        reach->gpstime_file = gpstime_file_;
        reach->has_gps_time = true;
      }
      reach->cleanup_dir = output;
      reach->source_metadata = FileMetadata(las);
      reach->total_records = header.count;
      reach->has_rgb = write_rgb;
      reach_data_ = reach;
    }
    const int32_t inf32 = std::numeric_limits<int32_t>::max();
    const int32_t ninf32 = std::numeric_limits<int32_t>::min();
    Vec3i min_kept_raw{inf32, inf32, inf32};
    Vec3i max_kept_raw{ninf32, ninf32, ninf32};
    const auto& coordinates = coordinates_file_;
    uint64_t excluded_count = 0, out_of_reach_count = 0;
    bool gps_t0_set = false;
    double gps_t0 = 0.0;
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
      std::vector<char> gps_io(write_scan_gps ? (4ULL << 20) : 0);
      std::ofstream gps_out;
      if (write_scan_gps) {
        gps_out.rdbuf()->pubsetbuf(gps_io.data(), std::streamsize(gps_io.size()));
        gps_out.open(retain_gps ? gpstime_file_ : temp_dyn_gps_file, std::ios::binary);
        if (!gps_out)
          throw std::runtime_error("Cannot create LAS GPS time cache");
      }
      std::vector<Vec3i> kept;
      std::vector<std::array<uint16_t, 3>> kept_rgb;
      std::vector<float> kept_gps;
      std::vector<LasPoint> in_reach_candidates;
      auto push_gps_rel = [&](double t) {
        if (!write_scan_gps)
          return;
        if (std::isfinite(t)) {
          if (!gps_t0_set) {
            gps_t0 = t;
            gps_t0_set = true;
          }
          kept_gps.push_back(float(t - gps_t0));
        } else {
          kept_gps.push_back(std::numeric_limits<float>::quiet_NaN());
        }
      };
      ScanLas(las, header, [&](uint64_t, const std::vector<LasPoint>& chunk) {
        kept.clear();
        if (write_rgb)
          kept_rgb.clear();
        if (write_scan_gps)
          kept_gps.clear();
        if (apply_warp) {
          in_reach_candidates.clear();
          in_reach_candidates.reserve(chunk.size());
          for (const auto& point : chunk) {
            if (!KeepLasPoint(point)) {
              ++excluded_count;
              continue;
            }
            if (reach_bounds && !Contains(*reach_bounds, point.raw)) {
              ++out_of_reach_count;
              continue;
            }
            in_reach_candidates.push_back(point);
          }
          drift_warp->WarpChunkToRaw(header, in_reach_candidates);
          for (const auto& point : in_reach_candidates) {
            kept.push_back(Vec3i{point.raw[0], point.raw[1], point.raw[2]});
            min_kept_raw = Vec3i{std::min(min_kept_raw.x, point.raw[0]),
                                 std::min(min_kept_raw.y, point.raw[1]),
                                 std::min(min_kept_raw.z, point.raw[2])};
            max_kept_raw = Vec3i{std::max(max_kept_raw.x, point.raw[0]),
                                 std::max(max_kept_raw.y, point.raw[1]),
                                 std::max(max_kept_raw.z, point.raw[2])};
            if (write_rgb)
              kept_rgb.push_back(point.rgb);
            push_gps_rel(point.gps_time);
            ++histogram[bin(point.raw[axis])];
          }
        } else {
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
            max_kept_raw = Vec3i{std::max(max_kept_raw.x, point.raw[0]),
                                 std::max(max_kept_raw.y, point.raw[1]),
                                 std::max(max_kept_raw.z, point.raw[2])};
            if (write_rgb)
              kept_rgb.push_back(point.rgb);
            push_gps_rel(point.gps_time);
            ++histogram[bin(point.raw[axis])];
          }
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
        if (write_scan_gps) {
          gps_out.write(reinterpret_cast<const char*>(kept_gps.data()),
                        std::streamsize(kept_gps.size() * sizeof(float)));
          if (!gps_out)
            throw std::runtime_error("Cannot write LAS GPS time cache");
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
      if (write_scan_gps) {
        gps_out.close();
        if (!gps_out)
          throw std::runtime_error("Incomplete LAS GPS time cache write");
        if (retain_gps)
          gps_t0_ = gps_t0;
      }
    }
    if (dynamic_filter && count_ > 0) {
      if (!las_has_gps) {
        dynamic_filter->PrimeFromPackedCache(header, {}, {}, 0.0, 0);
        dynamic_filter->AccumulateStats(count_, 0, 0);
      } else {
        dynamic_filter->PrimeFromPackedCache(header, coordinates_file_, temp_dyn_gps_file, gps_t0,
                                             count_);
        if (!dynamic_filter->Stats().synced_gps_time) {
          dynamic_filter->AccumulateStats(count_, 0, 0);
        } else {
          const fs::path filt_coords = output / "las-coordinates.filtered";
          const fs::path filt_rgb = write_rgb ? (output / "las-rgb.filtered") : fs::path{};
          struct FiltTempGuard {
            fs::path c, r;
            ~FiltTempGuard() {
              std::error_code ec;
              if (!c.empty())
                fs::remove(c, ec);
              if (!r.empty())
                fs::remove(r, ec);
            }
          } filt_guard{filt_coords, filt_rgb};

          std::vector<char> cin_io(4ULL << 20), gin_io(4ULL << 20), cout_io(4ULL << 20);
          std::ifstream c_in, g_in, r_in;
          std::ofstream c_out, r_out;
          c_in.rdbuf()->pubsetbuf(cin_io.data(), std::streamsize(cin_io.size()));
          g_in.rdbuf()->pubsetbuf(gin_io.data(), std::streamsize(gin_io.size()));
          c_out.rdbuf()->pubsetbuf(cout_io.data(), std::streamsize(cout_io.size()));
          c_in.open(coordinates_file_, std::ios::binary);
          g_in.open(temp_dyn_gps_file, std::ios::binary);
          c_out.open(filt_coords, std::ios::binary | std::ios::trunc);
          if (!c_in || !g_in || !c_out)
            throw std::runtime_error("Cannot open LAS caches for dynamic filtering compaction");
          std::vector<char> rin_io(write_rgb ? (4ULL << 20) : 0),
              rout_io(write_rgb ? (4ULL << 20) : 0);
          if (write_rgb) {
            r_in.rdbuf()->pubsetbuf(rin_io.data(), std::streamsize(rin_io.size()));
            r_out.rdbuf()->pubsetbuf(rout_io.data(), std::streamsize(rout_io.size()));
            r_in.open(reach->rgb_file, std::ios::binary);
            r_out.open(filt_rgb, std::ios::binary | std::ios::trunc);
            if (!r_in || !r_out)
              throw std::runtime_error("Cannot open LAS RGB caches for dynamic filtering");
          }

          const uint64_t pre_count = count_;
          count_ = 0;
          min_kept_raw = Vec3i{inf32, inf32, inf32};
          max_kept_raw = Vec3i{ninf32, ninf32, ninf32};
          std::fill(histogram.begin(), histogram.end(), 0ULL);

          const size_t ccap = static_cast<size_t>(std::min<uint64_t>(PointChunk, pre_count));
          std::vector<Vec3i> c_chunk(ccap), c_kept;
          std::vector<float> g_chunk(ccap);
          std::vector<std::array<uint16_t, 3>> r_chunk(write_rgb ? ccap : 0), r_kept;
          std::vector<uint8_t> drop;
          c_kept.reserve(ccap);
          if (write_rgb)
            r_kept.reserve(ccap);

          for (uint64_t off = 0; off < pre_count; off += PointChunk) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(PointChunk, pre_count - off));
            if (!c_in.read(reinterpret_cast<char*>(c_chunk.data()),
                           std::streamsize(n * sizeof(Vec3i))) ||
                !g_in.read(reinterpret_cast<char*>(g_chunk.data()),
                           std::streamsize(n * sizeof(float))))
              throw std::runtime_error("Truncated LAS caches during dynamic filtering compaction");
            if (write_rgb &&
                !r_in.read(reinterpret_cast<char*>(r_chunk.data()),
                           std::streamsize(n * sizeof(std::array<uint16_t, 3>))))
              throw std::runtime_error("Truncated LAS RGB cache during dynamic filtering");

            uint64_t near_c = 0, sync_c = 0;
            dynamic_filter->FilterPackedPointsConst(header, c_chunk.data(), sizeof(Vec3i), gps_t0,
                                                    g_chunk.data(), n, drop, near_c, sync_c);
            dynamic_filter->AccumulateStats(n, near_c, sync_c);

            c_kept.clear();
            if (write_rgb)
              r_kept.clear();
            for (size_t i = 0; i < n; ++i) {
              if (drop[i]) {
                ++excluded_count;
                continue;
              }
              const Vec3i& p = c_chunk[i];
              c_kept.push_back(p);
              if (write_rgb)
                r_kept.push_back(r_chunk[i]);
              min_kept_raw = Vec3i{std::min(min_kept_raw.x, p.x), std::min(min_kept_raw.y, p.y),
                                   std::min(min_kept_raw.z, p.z)};
              max_kept_raw = Vec3i{std::max(max_kept_raw.x, p.x), std::max(max_kept_raw.y, p.y),
                                   std::max(max_kept_raw.z, p.z)};
              const int a = axis == 0 ? p.x : axis == 1 ? p.y : p.z;
              ++histogram[bin(a)];
            }
            if (!c_kept.empty()) {
              c_out.write(reinterpret_cast<const char*>(c_kept.data()),
                          std::streamsize(c_kept.size() * sizeof(Vec3i)));
              if (!c_out)
                throw std::runtime_error("Cannot write filtered LAS coordinate cache");
              if (write_rgb) {
                r_out.write(reinterpret_cast<const char*>(r_kept.data()),
                            std::streamsize(r_kept.size() * sizeof(std::array<uint16_t, 3>)));
                if (!r_out)
                  throw std::runtime_error("Cannot write filtered LAS RGB cache");
              }
              count_ += c_kept.size();
            }
          }
          c_in.close();
          g_in.close();
          c_out.close();
          if (!c_out)
            throw std::runtime_error("Incomplete filtered LAS coordinate cache write");
          if (write_rgb) {
            r_in.close();
            r_out.close();
            if (!r_out)
              throw std::runtime_error("Incomplete filtered LAS RGB cache write");
          }
          std::error_code ec;
          fs::remove(coordinates_file_, ec);
          fs::rename(filt_coords, coordinates_file_);
          filt_guard.c.clear();
          if (write_rgb) {
            fs::remove(reach->rgb_file, ec);
            fs::rename(filt_rgb, reach->rgb_file);
            filt_guard.r.clear();
          }
        }
      }
      std::error_code ec;
      fs::remove(temp_dyn_gps_file, ec);
      temp_dyn_gps_file.clear();
    }
    if (!count_)
      throw std::runtime_error("No valid LAS points within camera reach");
    if (reach) {
      reach->kept_count = count_;
      reach->gps_t0 = gps_t0_;
      Eigen::Vector3d lo = Eigen::Vector3d::Constant(INFINITY);
      Eigen::Vector3d hi = Eigen::Vector3d::Constant(-INFINITY);
      for (int cx = 0; cx < 2; ++cx)
        for (int cy = 0; cy < 2; ++cy)
          for (int cz = 0; cz < 2; ++cz) {
            LasPoint corner;
            corner.raw = {cx ? max_kept_raw.x : min_kept_raw.x,
                          cy ? max_kept_raw.y : min_kept_raw.y,
                          cz ? max_kept_raw.z : min_kept_raw.z};
            const Eigen::Vector3d w = LasCoordinates(header, corner);
            lo = lo.cwiseMin(w);
            hi = hi.cwiseMax(w);
          }
      reach->bounds_lower = lo;
      reach->bounds_upper = hi;
      reach->has_bounds = true;
      reach->excluded_count = excluded_count;
      reach->out_of_reach_count = out_of_reach_count;
      reach_notifier.Fulfill(reach_data_);
    } else {
      reach_notifier.Fulfill(nullptr);
    }
    const auto mem = QueryDeviceMemory();
    const size_t budget = LasResidentBudgetBytes(cache_mb, mem.free_bytes);
    const Vec3f scale{float(header.scale.x()), float(header.scale.y()), float(header.scale.z())};

    fs::path slab_coords_path = coordinates_file_;
    fs::path slab_gps_path = retain_gps ? gpstime_file_ : fs::path{};
    fs::path dedup_temp_file;
    fs::path dedup_gps_temp_file;
    struct DedupTempGuard {
      fs::path& path;
      ~DedupTempGuard() {
        if (!path.empty()) {
          std::error_code ec;
          fs::remove(path, ec);
        }
      }
    } dedup_guard{dedup_temp_file}, dedup_gps_guard{dedup_gps_temp_file};

    const uint64_t vram_cap =
        std::min<uint64_t>(uint64_t(budget / sizeof(Surfel)), 100000000ULL);
    std::vector<Vec3i> chunk(PointChunk), own, rest;
    std::vector<float> gps_chunk(retain_gps ? PointChunk : 0);
    std::vector<Vec2f> gps_interval_chunk, own_gps;
    bool slab_gps_is_interval = false;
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
      std::vector<char> dedup_gps_out_io(retain_gps ? (4ULL << 20) : 0);
      std::ofstream dedup_gps_out;
      if (retain_gps) {
        dedup_gps_temp_file = output / "las-dedup-gps.cache";
        dedup_gps_out.rdbuf()->pubsetbuf(dedup_gps_out_io.data(),
                                         std::streamsize(dedup_gps_out_io.size()));
        dedup_gps_out.open(dedup_gps_temp_file, std::ios::binary);
        if (!dedup_gps_out)
          throw std::runtime_error("Cannot create LAS dedup GPS cache");
      }
      std::fill(histogram.begin(), histogram.end(), 0);
      const uint64_t orig_count = count_;
      uint64_t dedup_total = 0;

      struct TimedVec3i {
        Vec3i raw;
        float gps_rel = 0.f;
      };
      std::vector<TimedVec3i> timed_own;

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

      auto run_voxel_aligned_chunk_timed = [&](auto& self, size_t begin, size_t end) -> void {
        const size_t n = end - begin;
        if (n == 0)
          return;
        if (n <= kMaxDedupSlabPoints) {
          std::vector<Vec3i> pts_in(n);
          std::vector<float> gps_in(n);
          for (size_t i = 0; i < n; ++i) {
            pts_in[i] = timed_own[begin + i].raw;
            gps_in[i] = timed_own[begin + i].gps_rel;
          }
          std::vector<Vec2f> gps_out;
          const auto out = DedupVoxelCentroids(pts_in, min_kept_raw, scale, chosen_voxel,
                                               compute_.Handle(), &gps_in, &gps_out);
          if (!out.empty()) {
            dedup_out.write(reinterpret_cast<const char*>(out.data()),
                            std::streamsize(out.size() * sizeof(Vec3i)));
            dedup_gps_out.write(reinterpret_cast<const char*>(gps_out.data()),
                                std::streamsize(gps_out.size() * sizeof(Vec2f)));
            if (!dedup_out || !dedup_gps_out)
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
          const int64_t va = int64_t(std::floor(
              double(int64_t(axis_val(timed_own[i].raw)) - min_kept_a) * axis_scale * inv_voxel));
          lo_va = std::min(lo_va, va);
          hi_va = std::max(hi_va, va);
        }
        if (lo_va == hi_va) {
          for (size_t i = begin; i < end; i += kMaxDedupSlabPoints)
            self(self, i, std::min(end, i + kMaxDedupSlabPoints));
          return;
        }
        const int64_t mid_va = lo_va + (hi_va - lo_va) / 2;
        const auto mid_it = std::partition(
            timed_own.begin() + std::ptrdiff_t(begin), timed_own.begin() + std::ptrdiff_t(end),
            [&](const TimedVec3i& p) {
              const int64_t va = int64_t(std::floor(
                  double(int64_t(axis_val(p.raw)) - min_kept_a) * axis_scale * inv_voxel));
              return va <= mid_va;
            });
        const size_t mid = size_t(mid_it - timed_own.begin());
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
          std::vector<TimedVec3i> timed_buf;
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
          if (retain_gps)
            sc.timed_buf.reserve(kBufPoints);
          else
            sc.buf.reserve(kBufPoints);
        }
        {
          std::vector<char> scatter_io(4ULL << 20);
          std::ifstream packed;
          packed.rdbuf()->pubsetbuf(scatter_io.data(), std::streamsize(scatter_io.size()));
          packed.open(coordinates_file_, std::ios::binary);
          if (!packed)
            throw std::runtime_error("Cannot read LAS coordinate cache for dedup");
          std::vector<char> scatter_gps_io(retain_gps ? (4ULL << 20) : 0);
          std::ifstream gps_in;
          if (retain_gps) {
            gps_in.rdbuf()->pubsetbuf(scatter_gps_io.data(),
                                      std::streamsize(scatter_gps_io.size()));
            gps_in.open(gpstime_file_, std::ios::binary);
            if (!gps_in)
              throw std::runtime_error("Cannot read LAS GPS cache for dedup");
          }
          for (uint64_t read = 0; read < orig_count; read += PointChunk) {
            const size_t n = size_t(std::min<uint64_t>(PointChunk, orig_count - read));
            if (!packed.read(reinterpret_cast<char*>(chunk.data()),
                             std::streamsize(n * sizeof(Vec3i))))
              throw std::runtime_error("Truncated LAS coordinate cache during dedup");
            if (retain_gps &&
                !gps_in.read(reinterpret_cast<char*>(gps_chunk.data()),
                             std::streamsize(n * sizeof(float))))
              throw std::runtime_error("Truncated LAS GPS cache during dedup");
            for (size_t i = 0; i < n; ++i) {
              const int s = slab_of(chunk[i]);
              if (s < int(g_start) || s >= int(g_end))
                continue;
              auto& sc = group[size_t(s) - g_start];
              ++sc.count;
              if (retain_gps) {
                sc.timed_buf.push_back(TimedVec3i{chunk[i], gps_chunk[i]});
                if (sc.timed_buf.size() == kBufPoints) {
                  sc.out.write(reinterpret_cast<const char*>(sc.timed_buf.data()),
                               std::streamsize(sc.timed_buf.size() * sizeof(TimedVec3i)));
                  if (!sc.out)
                    throw std::runtime_error("Cannot write LAS dedup slab cache");
                  sc.timed_buf.clear();
                }
              } else {
                sc.buf.push_back(chunk[i]);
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
        }
        for (size_t s = 0; s < g_n; ++s) {
          auto& sc = group[s];
          if (retain_gps && !sc.timed_buf.empty()) {
            sc.out.write(reinterpret_cast<const char*>(sc.timed_buf.data()),
                         std::streamsize(sc.timed_buf.size() * sizeof(TimedVec3i)));
            if (!sc.out)
              throw std::runtime_error("Cannot write LAS dedup slab cache");
            sc.timed_buf.clear();
          } else if (!retain_gps && !sc.buf.empty()) {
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
          if (retain_gps) {
            timed_own.resize(sc.count);
            {
              std::ifstream in_slab(sc.path, std::ios::binary);
              if (!in_slab ||
                  !in_slab.read(reinterpret_cast<char*>(timed_own.data()),
                                std::streamsize(sc.count * sizeof(TimedVec3i))))
                throw std::runtime_error("Cannot read LAS dedup slab cache");
            }
            std::error_code ec;
            fs::remove(sc.path, ec);
            run_voxel_aligned_chunk_timed(run_voxel_aligned_chunk_timed, 0, timed_own.size());
          } else {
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
      }
      std::vector<TimedVec3i>().swap(timed_own);
      dedup_out.close();
      if (!dedup_out || dedup_total == 0)
        throw std::runtime_error("Incomplete LAS dedup cache");
      if (retain_gps) {
        dedup_gps_out.close();
        if (!dedup_gps_out)
          throw std::runtime_error("Incomplete LAS dedup GPS cache");
        slab_gps_path = dedup_gps_temp_file;
        slab_gps_is_interval = true;
      }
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
    std::ofstream surfel_gps_out;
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
        surfels.close();
        file_ = output / "las-surfels.cache";
        surfels.open(file_, std::ios::binary | std::ios::trunc);
        if (!surfels)
          throw std::runtime_error("Cannot create LAS surfel cache");
      }
      if (retain_gps) {
        surfel_gps_out.close();
        surfel_gps_file_ = output / "las-surfel-gps.cache";
        surfel_gps_out.open(surfel_gps_file_, std::ios::binary | std::ios::trunc);
        if (!surfel_gps_out)
          throw std::runtime_error("Cannot create LAS surfel GPS cache");
      }
      auto commit_slab = [&](size_t mine, const Vec3i& origin) {
        if (mine == 0)
          return;
        std::vector<Vec2f> sorted_gps;
        const auto result = SlabSurfels(
            own, mine, origin, scale, compute_.Handle(), stats_, retain_gps ? &own_gps : nullptr,
            retain_gps ? &sorted_gps : nullptr);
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
        if (retain_gps) {
          surfel_gps_out.write(reinterpret_cast<const char*>(sorted_gps.data()),
                               std::streamsize(sorted_gps.size() * sizeof(Vec2f)));
          if (!surfel_gps_out)
            throw std::runtime_error("Cannot write LAS surfel GPS cache");
        }
        stored += result.size();
        ++slabs_;
      };
      if (retain_gps && slab_gps_is_interval && gps_interval_chunk.size() < PointChunk)
        gps_interval_chunk.resize(PointChunk);
      auto read_slab_gps_chunk = [&](std::ifstream& gps_in, size_t n) {
        if (!retain_gps)
          return;
        if (slab_gps_is_interval) {
          if (!gps_in.read(reinterpret_cast<char*>(gps_interval_chunk.data()),
                           std::streamsize(n * sizeof(Vec2f))))
            throw std::runtime_error("Truncated LAS GPS interval cache");
        } else {
          if (!gps_in.read(reinterpret_cast<char*>(gps_chunk.data()),
                           std::streamsize(n * sizeof(float))))
            throw std::runtime_error("Truncated LAS GPS cache");
        }
      };
      auto gps_interval_at = [&](size_t idx) -> Vec2f {
        return slab_gps_is_interval ? gps_interval_chunk[idx]
                                    : Vec2f{gps_chunk[idx], gps_chunk[idx]};
      };

      try {
        if (slabs.size() == 1) {
          const auto [first, last] = slabs[0];
          const double lo = lower + first * bin_width,
                       hi = last == SlabBins ? std::numeric_limits<double>::infinity()
                                             : lower + last * bin_width;
          own.clear();
          rest.clear();
          own_gps.clear();
          Vec3i origin{inf32, inf32, inf32};
          std::vector<char> slab_io(4ULL << 20);
          std::ifstream packed;
          packed.rdbuf()->pubsetbuf(slab_io.data(), std::streamsize(slab_io.size()));
          packed.open(slab_coords_path, std::ios::binary);
          if (!packed)
            throw std::runtime_error("Cannot read LAS coordinate cache");
          std::vector<char> slab_gps_io(retain_gps ? (4ULL << 20) : 0);
          std::ifstream gps_in;
          if (retain_gps) {
            gps_in.rdbuf()->pubsetbuf(slab_gps_io.data(), std::streamsize(slab_gps_io.size()));
            gps_in.open(slab_gps_path, std::ios::binary);
            if (!gps_in)
              throw std::runtime_error("Cannot read LAS GPS cache");
          }
          for (uint64_t read = 0; read < count_; read += PointChunk) {
            const size_t n = size_t(std::min<uint64_t>(PointChunk, count_ - read));
            if (!packed.read(reinterpret_cast<char*>(chunk.data()),
                             std::streamsize(n * sizeof(Vec3i))))
              throw std::runtime_error("Truncated LAS coordinate cache");
            read_slab_gps_chunk(gps_in, n);
            for (size_t i = 0; i < n; ++i) {
              const auto& p = chunk[i];
              const int a = axis == 0 ? p.x : axis == 1 ? p.y : p.z, b = bin(a);
              const bool mine = b >= first && b < last;
              if (!mine && (a < lo - halo || a >= hi + halo))
                continue;
              if (mine) {
                own.push_back(p);
                if (retain_gps)
                  own_gps.push_back(gps_interval_at(i));
              } else {
                rest.push_back(p);
              }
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
              fs::path own_path, halo_path, own_gps_path;
              std::vector<char> own_io, halo_io, own_gps_io;
              std::ofstream own_out, halo_out, own_gps_out;
              std::vector<Vec3i> own_buf, halo_buf;
              std::vector<Vec2f> own_gps_buf;
              Vec3i origin{0, 0, 0};
              size_t own_count = 0, halo_count = 0;
              double lo = 0.0, hi = 0.0;
              int first = 0, last = 0;
              ~SlabScratch() {
                own_out.close();
                halo_out.close();
                own_gps_out.close();
                std::error_code ec;
                if (!own_path.empty())
                  fs::remove(own_path, ec);
                if (!halo_path.empty())
                  fs::remove(halo_path, ec);
                if (!own_gps_path.empty())
                  fs::remove(own_gps_path, ec);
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
              if (retain_gps) {
                sc.own_gps_path = output / ("slab-" + std::to_string(abs_s) + "-own-gps.bin");
                sc.own_gps_io.resize(512ULL << 10);
                sc.own_gps_out.rdbuf()->pubsetbuf(sc.own_gps_io.data(),
                                                  std::streamsize(sc.own_gps_io.size()));
                sc.own_gps_out.open(sc.own_gps_path, std::ios::binary);
                if (!sc.own_gps_out)
                  throw std::runtime_error("Cannot create LAS slab GPS partition cache");
                sc.own_gps_buf.reserve(kBufPoints);
              }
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
            auto flush_gps = [](std::ofstream& os, std::vector<Vec2f>& v) {
              if (v.empty())
                return;
              os.write(reinterpret_cast<const char*>(v.data()),
                       std::streamsize(v.size() * sizeof(Vec2f)));
              if (!os)
                throw std::runtime_error("Cannot write LAS slab GPS partition cache");
              v.clear();
            };
            {
              std::vector<char> slab_io(4ULL << 20);
              std::ifstream packed;
              packed.rdbuf()->pubsetbuf(slab_io.data(), std::streamsize(slab_io.size()));
              packed.open(slab_coords_path, std::ios::binary);
              if (!packed)
                throw std::runtime_error("Cannot read LAS coordinate cache");
              std::vector<char> slab_gps_io(retain_gps ? (4ULL << 20) : 0);
              std::ifstream gps_in;
              if (retain_gps) {
                gps_in.rdbuf()->pubsetbuf(slab_gps_io.data(),
                                          std::streamsize(slab_gps_io.size()));
                gps_in.open(slab_gps_path, std::ios::binary);
                if (!gps_in)
                  throw std::runtime_error("Cannot read LAS GPS cache");
              }
              for (uint64_t read = 0; read < count_; read += PointChunk) {
                const size_t n = size_t(std::min<uint64_t>(PointChunk, count_ - read));
                if (!packed.read(reinterpret_cast<char*>(chunk.data()),
                                 std::streamsize(n * sizeof(Vec3i))))
                  throw std::runtime_error("Truncated LAS coordinate cache");
                read_slab_gps_chunk(gps_in, n);
                for (size_t i = 0; i < n; ++i) {
                  const auto& p = chunk[i];
                  const int a = axis == 0 ? p.x : axis == 1 ? p.y : p.z;
                  const int b = bin(a);
                  const int own_local = bin_to_local[size_t(b)];
                  if (own_local >= 0) {
                    auto& sc = group[size_t(own_local)];
                    sc.own_buf.push_back(p);
                    if (retain_gps)
                      sc.own_gps_buf.push_back(gps_interval_at(i));
                    ++sc.own_count;
                    sc.origin = Vec3i{std::min(sc.origin.x, p.x), std::min(sc.origin.y, p.y),
                                      std::min(sc.origin.z, p.z)};
                    if (sc.own_buf.size() == kBufPoints) {
                      flush_vec(sc.own_out, sc.own_buf);
                      if (retain_gps)
                        flush_gps(sc.own_gps_out, sc.own_gps_buf);
                    }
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
              if (retain_gps)
                flush_gps(sc.own_gps_out, sc.own_gps_buf);
              sc.own_out.close();
              sc.halo_out.close();
              if (retain_gps)
                sc.own_gps_out.close();
              if (!sc.own_out || !sc.halo_out || (retain_gps && !sc.own_gps_out))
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
              if (retain_gps) {
                own_gps.resize(sc.own_count);
                std::ifstream in_gps(sc.own_gps_path, std::ios::binary);
                if (!in_gps ||
                    !in_gps.read(reinterpret_cast<char*>(own_gps.data()),
                                 std::streamsize(sc.own_count * sizeof(Vec2f))))
                  throw std::runtime_error("Cannot read LAS slab GPS partition");
              }
              std::error_code ec;
              fs::remove(sc.own_path, ec);
              fs::remove(sc.halo_path, ec);
              if (retain_gps)
                fs::remove(sc.own_gps_path, ec);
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
    if (!reach_data_) {
      std::error_code ec;
      fs::remove(coordinates_file_, ec);
      if (!gpstime_file_.empty())
        fs::remove(gpstime_file_, ec);
    }
    coordinates_file_.clear();
    gpstime_file_.clear();
    if (stored != count_)
      throw std::runtime_error("LAS normal slabs do not cover every kept point");
    if (!resident_) {
      surfels.close();
      if (!surfels)
        throw std::runtime_error("Incomplete LAS surfel cache write");
    }
    if (retain_gps) {
      surfel_gps_out.close();
      if (!surfel_gps_out)
        throw std::runtime_error("Incomplete LAS surfel GPS cache write");
      has_surfel_gps_ = true;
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
  void PrimeDynamicFilterClock(const LasHeader& header, DynamicLasFilter& filter) const {
    if (filter.IsPrimed() || filter.ClockChecked())
      return;
    if (reach_data_ && reach_data_->has_gps_time &&
        fs::is_regular_file(reach_data_->coordinates_file) &&
        fs::is_regular_file(reach_data_->gpstime_file)) {
      filter.PrimeFromPackedCache(header, reach_data_->coordinates_file, reach_data_->gpstime_file,
                                  reach_data_->gps_t0, reach_data_->kept_count);
      return;
    }
    if (!has_surfel_gps_ || surfel_gps_file_.empty()) {
      filter.PrepareClockModeFromRelIntervals(header, 0.0, nullptr, 0);
      filter.FinalizeClockCheckUnsynced();
      return;
    }
    std::vector<char> io_buf(4ULL << 20);
    std::ifstream gps_in;
    gps_in.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
    gps_in.open(surfel_gps_file_, std::ios::binary);
    if (!gps_in)
      throw std::runtime_error("Cannot read LAS surfel GPS cache for clock probing");
    constexpr uint64_t kProbeChunk = 4000000ULL;
    std::vector<Vec2f> gbuf(static_cast<size_t>(std::min<uint64_t>(kProbeChunk, count_)));
    for (uint64_t off = 0; off < count_ && !filter.ClockChecked(); off += kProbeChunk) {
      const size_t n = size_t(std::min<uint64_t>(kProbeChunk, count_ - off));
      if (!gps_in.read(reinterpret_cast<char*>(gbuf.data()), std::streamsize(n * sizeof(Vec2f))))
        throw std::runtime_error("Truncated LAS surfel GPS cache during clock probing");
      filter.PrepareClockModeFromRelIntervals(header, gps_t0_, gbuf.data(), n);
    }
    if (!filter.ClockChecked())
      filter.FinalizeClockCheckUnsynced();
  }
  void ApplyDynamicFilter(const LasHeader& header, DynamicLasFilter& filter,
                          bool update_stats = true, int workers = 0) {
    struct GpsCleanup {
      fs::path& path;
      bool& flag;
      ~GpsCleanup() {
        flag = false;
        if (!path.empty()) {
          std::error_code ec;
          fs::remove(path, ec);
          path.clear();
        }
      }
    } cleanup{surfel_gps_file_, has_surfel_gps_};

    PrimeDynamicFilterClock(header, filter);
    if (!has_surfel_gps_ || surfel_gps_file_.empty() || !filter.Stats().synced_gps_time ||
        count_ == 0) {
      if (update_stats)
        filter.AccumulateStats(count_, 0, 0);
      return;
    }

    const auto started = Clock::now();
    compute_.Synchronize();
    upload_.Synchronize();
    std::vector<char> gps_io(4ULL << 20);
    std::ifstream gps_in;
    gps_in.rdbuf()->pubsetbuf(gps_io.data(), std::streamsize(gps_io.size()));
    gps_in.open(surfel_gps_file_, std::ios::binary);
    if (!gps_in)
      throw std::runtime_error("Cannot read LAS surfel GPS cache");
    std::fstream surfel_io;
    if (!resident_) {
      surfel_io.open(file_, std::ios::binary | std::ios::in | std::ios::out);
      if (!surfel_io)
        throw std::runtime_error("Cannot open LAS surfel cache for dynamic filtering");
    }

    constexpr uint64_t kFilterChunk = 4000000ULL;
    const size_t max_chunk = size_t(std::min<uint64_t>(kFilterChunk, count_));
    std::vector<Surfel> sbuf(max_chunk);
    std::vector<Vec2f> gbuf(max_chunk);
    std::vector<uint8_t> drop;
    uint64_t total_near = 0;
    uint64_t total_sync = 0;
    for (uint64_t off = 0; off < count_; off += kFilterChunk) {
      const size_t n = size_t(std::min<uint64_t>(kFilterChunk, count_ - off));
      if (!gps_in.read(reinterpret_cast<char*>(gbuf.data()), std::streamsize(n * sizeof(Vec2f))))
        throw std::runtime_error("Truncated LAS surfel GPS cache");
      if (resident_) {
        CopyD2HAsync(sbuf.data(), static_cast<const Surfel*>(resident_->data) + off,
                     n * sizeof(Surfel), compute_.Handle());
        compute_.Synchronize();
      } else {
        surfel_io.seekg(std::streamoff(off * sizeof(Surfel)), std::ios::beg);
        if (!surfel_io.read(reinterpret_cast<char*>(sbuf.data()),
                            std::streamsize(n * sizeof(Surfel))))
          throw std::runtime_error("Truncated LAS surfel cache during dynamic filtering");
      }
      uint64_t near_c = 0;
      uint64_t sync_c = 0;
      filter.FilterRawPointsFromRelIntervals(header, sbuf.data(), sizeof(Surfel), gps_t0_,
                                             gbuf.data(), n, drop, near_c, sync_c, workers);
      total_near += near_c;
      total_sync += sync_c;
      bool modified = false;
      for (size_t i = 0; i < n; ++i) {
        if (drop[i] && sbuf[i].radius >= 0.f) {
          sbuf[i].radius = -1.f;
          modified = true;
        }
      }
      if (modified) {
        if (resident_) {
          CopyH2D(static_cast<Surfel*>(resident_->data) + off, sbuf.data(), n * sizeof(Surfel));
        } else {
          surfel_io.seekp(std::streamoff(off * sizeof(Surfel)), std::ios::beg);
          surfel_io.write(reinterpret_cast<const char*>(sbuf.data()),
                          std::streamsize(n * sizeof(Surfel)));
          if (!surfel_io)
            throw std::runtime_error("Cannot update LAS surfel cache during dynamic filtering");
        }
      }
    }
    if (update_stats)
      filter.AccumulateStats(count_, total_near, total_sync);
    Log("Applied dynamic filter to reused LAS surfels (" + std::to_string(count_) +
        " surfels) in " + std::to_string(Seconds(started)) + " s");
  }
  void Finish() {
    compute_.Synchronize();
    upload_.Synchronize();
    resident_.reset();
    for (auto& slot : transfers_)
      slot.reset();
    std::error_code ec;
    if (!file_.empty()) {
      fs::remove(file_, ec);
      file_.clear();
    }
    if (!surfel_gps_file_.empty()) {
      fs::remove(surfel_gps_file_, ec);
      surfel_gps_file_.clear();
    }
    has_surfel_gps_ = false;
    reach_data_.reset();
    if (!scratch_dir_.empty())
      fs::remove(scratch_dir_, ec);
  }
};
fs::path ExtraMask(const SupervisionOptions& options, const std::string& name) {
  const fs::path png = options.mask_dir / fs::u8path(name + ".png");
  if (fs::exists(png))
    return png;
  const fs::path gsmk = options.mask_dir / fs::u8path(name + kBundleMaskExt);
  if (fs::exists(gsmk))
    return gsmk;
  return png;
}
fs::path StaticMaskPath(const fs::path& masks, uint32_t image) {
  return MaskCacheFile(masks, image);
}
struct SupervisionMasks {
  Image static_mask;
  Image allowed;
  Image full_mask;
  Image raw_ignore_grid;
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
SupervisionMasks BuildStaticAndAllowedMasks(const Scene& scene, const fs::path& masks,
                                            uint32_t image, const Camera& camera,
                                            const SupervisionOptions& options,
                                            bool force_full_mask = false) {
  Image raw = ReadImage(StaticMaskPath(masks, image), ImageReadMode::Gray);
  Image extra;
  if (!options.mask_dir.empty()) {
    const fs::path extra_path = ExtraMask(options, scene.images[image].name);
    if (fs::exists(extra_path)) {
      extra = ReadImage(extra_path, ImageReadMode::Gray);
      if (extra.width != raw.width || extra.height != raw.height)
        throw std::runtime_error("Geometry exclusion mask must match its original image");
    }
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
  const bool need_full = options.fuse_geo_sky || options.ignore_out_of_box || force_full_mask;
  const bool track_raw_ignore = need_full && !extra.Empty();
  const uint8_t all_bits = track_raw_ignore ? 7u : 3u;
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
        if (rv == 0)
          bits |= track_raw_ignore ? 5u : 1u;
        else if (erow && erow[sx] != 255)
          bits |= 1u;
        if (rv == 128)
          bits |= 2u;
        if (bits == all_bits)
          break;
      }
      hrow[dx] = bits;
    }
  }
  Image ignore_grid = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  Image sky_grid = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  Image raw_ignore_grid =
      track_raw_ignore ? Image::Create(dst_w, dst_h, 1, PixelType::U8, false) : Image{};
  for (int dy = 0; dy < dst_h; ++dy) {
    const auto yspan = ys[size_t(dy)];
    uint8_t* irow = ignore_grid.Row<uint8_t>(dy);
    uint8_t* srow = sky_grid.Row<uint8_t>(dy);
    uint8_t* rrow = track_raw_ignore ? raw_ignore_grid.Row<uint8_t>(dy) : nullptr;
    const uint8_t* first_h = horiz.data() + size_t(yspan.start) * size_t(dst_w);
    for (int dx = 0; dx < dst_w; ++dx) {
      uint8_t bits = first_h[dx];
      for (int sy = yspan.start + 1; sy < yspan.end && bits != all_bits; ++sy)
        bits |= horiz[size_t(sy) * size_t(dst_w) + size_t(dx)];
      irow[dx] = (bits & 1u) ? 255 : 0;
      srow[dx] = (bits & 2u) ? 255 : 0;
      if (rrow)
        rrow[dx] = (bits & 4u) ? 255 : 0;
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
  Image full_mask;
  if (need_full) {
    full_mask = options.crop ? Crop(raw, Rect{wx, wy, cw, ch}) : std::move(raw);
    if (!track_raw_ignore)
      raw_ignore_grid = std::move(ignore_grid);
  }
  return {std::move(static_mask), std::move(allowed), std::move(full_mask),
          std::move(raw_ignore_grid)};
}
std::pair<uint64_t, uint64_t> Counts(ImageView depth, ImageView normal) {
  if (depth.type != PixelType::U16 || depth.channels != 1 || normal.type != PixelType::U8 ||
      normal.channels != 2 || depth.width != normal.width || depth.height != normal.height)
    throw std::runtime_error("Supervision map pixel layout differs from GSD/GSN contract");
  uint64_t depths = 0, normals = 0;
  for (int y = 0; y < depth.height; ++y) {
    const auto* d = depth.Row<uint16_t>(y);
    const auto* n = normal.Row<uint8_t>(y);
    for (int x = 0; x < depth.width; ++x, n += 2) {
      const bool has_depth = d[x] != 0;
      const bool u_inv = (n[0] == kNormalOct16Invalid);
      const bool v_inv = (n[1] == kNormalOct16Invalid);
      if (u_inv != v_inv)
        throw std::runtime_error("Corrupt half-invalid Oct16 normal pixel");
      const bool has_normal = !u_inv;
      if (has_depth && d[x] < MinValidSsiDepth)
        throw std::runtime_error("SSI depth pixel outside [0.02, 1.0] * 65535 range");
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
             {"input_size", manifest.at("geometry_size")}};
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

std::vector<Eigen::Matrix3d> BuildRollingNegRotations(const Eigen::Vector3d* omega, int axis_len) {
  std::vector<Eigen::Matrix3d> r_neg;
  if (!omega || omega->isZero() || axis_len <= 0)
    return r_neg;
  r_neg.resize(size_t(axis_len));
  for (int c = 0; c < axis_len; ++c) {
    const double s = (c + 0.5 - 0.5 * axis_len) / axis_len;
    r_neg[size_t(c)] = RodriguesMatrix(-s * (*omega));
  }
  return r_neg;
}

Image ComputeOutOfBoxGrid(const MonocularLens& lens, const Pose& pose,
                          const std::vector<Eigen::Matrix3d>& r_neg, int axis,
                          const Image& metric_depth, const Image* las_depth,
                          const RoiCropBox& box) {
  const int w = lens.grid.width, h = lens.grid.height;
  if (!box.valid || metric_depth.Empty() || metric_depth.width != w || metric_depth.height != h)
    return {};
  const Eigen::Vector3d box_c = 0.5 * (box.min + box.max);
  const Eigen::Vector3d box_h = 0.5 * (box.max - box.min);
  const double cy = std::cos(box.yaw_rad), sy = std::sin(box.yaw_rad);
  const Eigen::Vector3d dp = pose.Center() - box_c;
  const Eigen::Vector3d c_loc(dp.x() * cy + dp.y() * sy, -dp.x() * sy + dp.y() * cy, dp.z());

  const bool rolling = !r_neg.empty();
  const Eigen::Matrix3d r_wc = pose.Rotation().toRotationMatrix().transpose();
  Image raw_oob = Image::Create(w, h, 1, PixelType::U8, true);
  Image in_box_fg = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 0; y < h; ++y) {
    const float* md_row = metric_depth.Row<float>(y);
    const float* las_row =
        (las_depth && !las_depth->Empty()) ? las_depth->Row<float>(y) : nullptr;
    const float* ray_row = lens.rays.Row<float>(y);
    uint8_t* dst = raw_oob.Row<uint8_t>(y);
    uint8_t* fg_dst = in_box_fg.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      const float md = md_row[x];
      const float ld = las_row ? las_row[x] : 0.f;
      if (!(md > 0.f) && !(ld > 0.f))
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
      if (ld > 0.f && double(ld) <= t_exit + OutOfBoxLasMarginM) {
        fg_dst[x] = 255;
        continue;
      }
      if (!(md > 0.f))
        continue;
      if (double(md) > t_exit + OutOfBoxDepthMarginM)
        dst[x] = 255;
      else
        fg_dst[x] = 255;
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
  // Carve a 1-grid-pixel anti-aliasing margin ONLY around in-box foreground surfaces (door/window
  // frames, roof ridges, bare branches), never where out-of-box buildings meet open sky or ignore.
  if (CountNonZero(in_box_fg) > 0) {
    const Image fg_guard =
        Dilate(in_box_fg, 3, 3, MorphShape::Rect, BorderMode::Constant, 0.0);
    for (size_t i = 0; i < filtered.Pixels(); ++i) {
      if (fg_guard.bytes[i])
        filtered.bytes[i] = 0;
    }
  }
  return filtered;
}
Image BuildUpperGeoNoLasGrid(const MonocularLens& lens, const Pose& pose,
                             const std::vector<Eigen::Matrix3d>& r_neg, int axis,
                             const Image& geo_sky, const Image* las_depth,
                             const Image& raw_ignore_grid) {
  const int w = lens.grid.width, h = lens.grid.height;
  if (geo_sky.type != PixelType::U8 || geo_sky.channels != 1 ||
      geo_sky.width != w || geo_sky.height != h)
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Sky mask differs from supervision grid");
#else
    throw std::runtime_error("Geometry sky mask differs from supervision grid");
#endif
  if (raw_ignore_grid.type != PixelType::U8 || raw_ignore_grid.channels != 1 ||
      raw_ignore_grid.width != w || raw_ignore_grid.height != h)
    throw std::runtime_error("Raw ignore grid differs from supervision grid");
  const bool rolling = !r_neg.empty();
  const Eigen::Matrix3d r_cw = pose.Rotation().toRotationMatrix();
  const Eigen::Vector3d up_cam = r_cw.col(2);
  Image geo_sky_grid = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 0; y < h; ++y) {
    const uint8_t* sky_row = geo_sky.Row<uint8_t>(y);
    const float* las_row =
        (las_depth && !las_depth->Empty()) ? las_depth->Row<float>(y) : nullptr;
    const float* ray_row = lens.rays.Row<float>(y);
    uint8_t* dst_row = geo_sky_grid.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      if (!sky_row[x])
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
      if (up_cam.dot(r_ref) > GeoSkyMinWorldRayZ)
        dst_row[x] = 255;
    }
  }
  const int k_sky = 2 * GeoSkyIgnoreMarginGridPx + 1;
  const Image ignore_rim =
      Dilate(raw_ignore_grid, k_sky, k_sky, MorphShape::Ellipse, BorderMode::Constant, 0.0);
  for (size_t i = 0; i < geo_sky_grid.Pixels(); ++i)
    if (ignore_rim.bytes[i])
      geo_sky_grid.bytes[i] = 0;
  return Erode(geo_sky_grid, 5, 5, MorphShape::Ellipse, BorderMode::Constant, 0.0);
}
Image BuildIndoorSkyIgnoreGrid(const MonocularLens& lens, const Pose& pose,
                               const std::vector<Eigen::Matrix3d>& r_neg, int axis,
                               const Image& geo_sky, const Image* las_depth,
                               const Image& full_mask, const Image& raw_ignore_grid) {
  if (full_mask.Empty() || full_mask.type != PixelType::U8 || full_mask.channels != 1 ||
      full_mask.width != lens.source.width || full_mask.height != lens.source.height)
    throw std::runtime_error("Delivered static mask differs from camera dimensions");
  const Image eroded =
      BuildUpperGeoNoLasGrid(lens, pose, r_neg, axis, geo_sky, las_depth, raw_ignore_grid);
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
                                     float raw_las_depth, bool geo_invalid, float metric_depth) {
  if (raw_las_depth > 0.f)
    return false;
  if (!(dw.z() < -0.05 && dw.z() > FarHorizonMinWorldRayZ))
    return false;
  if (geo_invalid || !(metric_depth > 0.f))
    return true;
  if (!has_box)
    return false;
  const Eigen::Vector3d d_loc(dw.x() * cy + dw.y() * sy, -dw.x() * sy + dw.y() * cy, dw.z());
  const double t_exit = RayExitObbDistance(c_loc, box_h, d_loc);
  return t_exit > 0.0 && double(metric_depth) > FarHorizonExitRatio * t_exit &&
         double(metric_depth) > FarHorizonMinDepthM;
}

OutdoorMaskFusionSummary FuseGeoSkyMaskInPlace(
    const MonocularLens& lens, const Pose& pose, const std::vector<Eigen::Matrix3d>& r_neg,
    int axis, const Image& geo_sky, const Image& geo_invalid, const Image& geo_see_through,
    const Image* las_depth, const Image* metric_depth, const RoiCropBox* roi_box,
    const Image* oob_grid, const Image& raw_ignore_grid, Image& full_mask,
    const fs::path& dst_mask_path, ImageView rgb_blind = {}) {
  const int w = lens.grid.width, h = lens.grid.height;
  if (full_mask.Empty() || full_mask.type != PixelType::U8 || full_mask.channels != 1 ||
      full_mask.width != lens.source.width || full_mask.height != lens.source.height)
    throw std::runtime_error("Delivered static mask differs from camera dimensions: " +
                             dst_mask_path.u8string());
  if (geo_invalid.type != PixelType::U8 || geo_invalid.channels != 1 ||
      geo_invalid.width != w || geo_invalid.height != h)
    throw std::runtime_error("Geometry invalid mask differs from supervision grid");

  const bool rolling = !r_neg.empty();
  const Eigen::Matrix3d r_cw = pose.Rotation().toRotationMatrix();
  const Eigen::Vector3d up_cam = r_cw.col(2);
  const int full_w = full_mask.width, full_h = full_mask.height;
  const size_t full_n = full_mask.Pixels();
  const Image geo_sky_eroded =
      BuildUpperGeoNoLasGrid(lens, pose, r_neg, axis, geo_sky, las_depth, raw_ignore_grid);
  const bool apply_sky = CountNonZero(geo_sky_eroded) > 0;
  uint64_t promoted = 0;
  if (apply_sky) {
    std::vector<uint8_t> sky_row_nz(size_t(h), 0);
    for (int gy = 0; gy < h; ++gy) {
      const uint8_t* r = geo_sky_eroded.Row<uint8_t>(gy);
      for (int gx = 0; gx < w; ++gx)
        if (r[gx]) {
          sky_row_nz[size_t(gy)] = 1;
          break;
        }
    }
    const auto x_lin = BuildLinearSpans(w, full_w);
    const auto y_lin = BuildLinearSpans(h, full_h);
    auto eval_lin_ge128 = [&](const uint8_t* r0, const uint8_t* r1, const LinearSpan& ys,
                              const LinearSpan& xs) -> bool {
      const uint8_t v00 = r0[xs.i0], v01 = r0[xs.i1];
      const uint8_t v10 = r1[xs.i0], v11 = r1[xs.i1];
      if ((v00 | v01 | v10 | v11) == 0)
        return false;
      if ((v00 & v01 & v10 & v11) == 255)
        return true;
      const float h0 = xs.w0 * float(v00) + xs.w1 * float(v01);
      const float h1 = xs.w0 * float(v10) + xs.w1 * float(v11);
      return int(ys.w0 * h0 + ys.w1 * h1 + 0.5f) >= 128;
    };
    for (int y = 0; y < full_h; ++y) {
      const auto& ys = y_lin[size_t(y)];
      const bool row_sky =
          sky_row_nz[size_t(ys.i0)] != 0 || sky_row_nz[size_t(ys.i1)] != 0;
      if (!row_sky)
        continue;
      const uint8_t* sky_r0 = geo_sky_eroded.Row<uint8_t>(ys.i0);
      const uint8_t* sky_r1 = geo_sky_eroded.Row<uint8_t>(ys.i1);
      uint8_t* row = full_mask.Row<uint8_t>(y);
      for (int x = 0; x < full_w; ++x) {
        if (row[x] != 255)
          continue;
        const auto& xs = x_lin[size_t(x)];
        if (eval_lin_ge128(sky_r0, sky_r1, ys, xs)) {
          row[x] = 128;
          ++promoted;
        }
      }
    }
  }

  const Image las_solid = BuildLasSolidGrid(
      las_depth, metric_depth, geo_invalid,
      0.5 * (lens.grid.params[0] + lens.grid.params[1]), rgb_blind);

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
    const uint8_t* inv_row = geo_invalid.Row<uint8_t>(y);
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

  // Outdoor out-of-box regions (both below-horizon exterior ground and above-horizon distant
  // buildings/hills with no in-box LAS support) encode into Exterior Transition Keep (176)
  // instead of In-Box Transition Keep (192) or Ignore (0): excluding exterior surfaces from
  // 128 skybox fitting and sky-opacity penalty while preventing downstream photometric pull and
  // dynamic 1.0x ROI weight flips when in-box foreground splats expand toward exterior rays.
  const bool has_oob = oob_grid && !oob_grid->Empty();
  if (has_oob) {
    if (oob_grid->width != w || oob_grid->height != h || oob_grid->type != PixelType::U8 ||
        oob_grid->channels != 1)
      throw std::runtime_error("Outdoor OOB grid differs from supervision grid");
    for (size_t i = 0; i < solid_grid.Pixels(); ++i) {
      if (oob_grid->bytes[i])
        solid_grid.bytes[i] = 0;
    }
  }
  // Demote connected see-through transparent regions (glass curtain walls, windows, backboards)
  // from Solid Keep (255) to Transition Keep (192) on outdoor scenes so 3DGS avoids forcing an
  // opaque alpha>=0.98 barrier and full-weight normal loss across dual-layer reflections.
  Image see_through_filtered;
  if (!geo_see_through.Empty() && geo_see_through.width == w && geo_see_through.height == h &&
      int(CountNonZero(geo_see_through)) >= OutOfBoxMinCompArea) {
    const ConnectedComponents st_cc = ConnectedComponentsWithStats(geo_see_through, 8);
    see_through_filtered = Image::Create(w, h, 1, PixelType::U8, true);
    for (size_t i = 0; i < st_cc.labels.size(); ++i) {
      const int32_t lbl = st_cc.labels[i];
      if (lbl > 0 && st_cc.stats[size_t(lbl)].area >= OutOfBoxMinCompArea)
        see_through_filtered.bytes[i] = 255;
    }
  }
  const bool has_see_through = !see_through_filtered.Empty();
  // Compute a crisp full-resolution sky rim AFTER geometry sky promotion so newly promoted sky
  // pixels also keep a >=1 training-pixel Transition (192) border at 2x downsample without
  // stripping narrow pillars/frames via coarse supervision-grid dilation.
  const int sky_rim_radius =
      std::clamp(int(std::lround(3.5 * double(std::max(full_w, full_h)) / 3600.0)), 1, 4);
  const Image sky_rim_full = BuildFullResSkyRimMask(full_mask, sky_rim_radius);
  const bool has_sky_rim = !sky_rim_full.Empty();

  const double sx_scale = double(w) / double(full_w);
  const double sy_scale = double(h) / double(full_h);
  std::vector<int> near_sx(static_cast<size_t>(full_w));
  for (int x = 0; x < full_w; ++x)
    near_sx[size_t(x)] = std::min(int(std::floor(x * sx_scale)), w - 1);
  uint64_t solid_keep = 0;
  uint64_t transition_keep = 0;
  uint64_t see_through_transition = 0;
  uint64_t oob_demoted = 0;
  for (int y = 0; y < full_h; ++y) {
    const int sy = std::min(int(std::floor(y * sy_scale)), h - 1);
    const uint8_t* solid_row = solid_grid.Row<uint8_t>(sy);
    const uint8_t* oob_row = has_oob ? oob_grid->Row<uint8_t>(sy) : nullptr;
    const uint8_t* st_row = has_see_through ? see_through_filtered.Row<uint8_t>(sy) : nullptr;
    const uint8_t* rim_row = has_sky_rim ? sky_rim_full.Row<uint8_t>(y) : nullptr;
    uint8_t* row = full_mask.Row<uint8_t>(y);
    for (int x = 0; x < full_w; ++x) {
      if (row[x] == 255) {
        const int sx = near_sx[size_t(x)];
        const bool non_solid = solid_row[sx] == 0;
        const bool is_rim = rim_row && rim_row[x] != 0;
        const bool is_st = st_row && st_row[sx] != 0;
        const bool is_oob = oob_row && oob_row[sx] != 0;
        if (is_oob && !is_st) {
          row[x] = kMaskExteriorTransition;
          ++transition_keep;
          ++oob_demoted;
        } else if (non_solid || is_rim || is_st) {
          row[x] = 192;
          ++transition_keep;
          if (!non_solid && !is_rim && is_st)
            ++see_through_transition;
        } else {
          ++solid_keep;
        }
      }
    }
  }

  return {promoted, oob_demoted, solid_keep, transition_keep, see_through_transition,
          uint64_t(full_n)};
}

OutdoorMaskFusionSummary FuseGeoSkyMask(
    const MonocularLens& lens, const Pose& pose, const std::vector<Eigen::Matrix3d>& r_neg,
    int axis, const Image& geo_sky, const Image& geo_invalid, const Image& geo_see_through,
    const Image* las_depth, const Image* metric_depth, const RoiCropBox* roi_box,
    const Image* oob_grid, const Image& raw_ignore_grid, Image full_mask,
    const fs::path& dst_mask_path, ImageView rgb_blind = {}) {
  const auto counts = FuseGeoSkyMaskInPlace(
      lens, pose, r_neg, axis, geo_sky, geo_invalid, geo_see_through, las_depth, metric_depth,
      roi_box, oob_grid, raw_ignore_grid, full_mask, dst_mask_path, rgb_blind);
  WriteImage(dst_mask_path, full_mask, 1);
  return counts;
}

struct WrittenSupervision {
  uint32_t id;
  Json row;
  uint64_t sky_promoted_pixels = 0;
  uint64_t oob_ignored_pixels = 0;
  uint64_t oob_demoted_pixels = 0;
  uint64_t solid_keep_pixels = 0;
  uint64_t transition_keep_pixels = 0;
  uint64_t see_through_transition_pixels = 0;
  uint64_t sky_total_pixels = 0;
  uint64_t dyn_masked_pixels = 0;
};

using SupervisionWritePool = BoundedResultPool<WrittenSupervision>;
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
Image BuildIndoorWindowSkyIgnoreGrid(const Camera& source_camera, const Camera& grid_camera,
                                     const Pose& pose, const Image& geo_sky,
                                     const Image* las_depth, const Image& full_mask,
                                     const Image& raw_ignore_grid) {
  const MonocularLens lens = PlanMonocularLens(
      source_camera, grid_camera, std::max(grid_camera.width, grid_camera.height));
  return BuildIndoorSkyIgnoreGrid(lens, pose, {}, 0, geo_sky, las_depth, full_mask,
                                  raw_ignore_grid);
}
OutdoorMaskFusionSummary FuseOutdoorMaskInPlace(
    const Camera& source_camera, const Camera& grid_camera, const Pose& pose,
    const Image& geo_sky, const Image& geo_invalid, const Image& geo_see_through,
    const Image* las_depth, const Image* metric_depth, const RoiCropBox* roi_box,
    const Image* oob_grid, const Image& raw_ignore_grid, Image& full_mask,
    ImageView rgb_blind) {
  const MonocularLens lens = PlanMonocularLens(
      source_camera, grid_camera, std::max(grid_camera.width, grid_camera.height));
  return FuseGeoSkyMaskInPlace(
      lens, pose, {}, 0, geo_sky, geo_invalid, geo_see_through, las_depth, metric_depth,
      roi_box, oob_grid, raw_ignore_grid, full_mask, fs::path("<in-memory>"), rgb_blind);
}
bool IsDistantNoLasBelowHorizon(const Pose& pose, const Eigen::Vector3d& world_ray,
                                float raw_las_depth, bool geo_invalid, float metric_depth,
                                const RoiCropBox* roi_box) {
  const bool has_box = roi_box && roi_box->valid;
  if (!has_box) {
    return IsDistantNoLasBelowHorizonLocal(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 1.0,
                                           0.0, false, world_ray, raw_las_depth, geo_invalid,
                                           metric_depth);
  }
  const Eigen::Vector3d box_h = 0.5 * (roi_box->max - roi_box->min);
  const double box_cy = std::cos(roi_box->yaw_rad), box_sy = std::sin(roi_box->yaw_rad);
  const Eigen::Vector3d dp = pose.Center() - 0.5 * (roi_box->min + roi_box->max);
  const Eigen::Vector3d c_loc(dp.x() * box_cy + dp.y() * box_sy,
                              -dp.x() * box_sy + dp.y() * box_cy, dp.z());
  return IsDistantNoLasBelowHorizonLocal(c_loc, box_h, box_cy, box_sy, true, world_ray,
                                         raw_las_depth, geo_invalid, metric_depth);
}
void RequantizeDepthU16AfterMasking(const Image& verified_depth, Image& depth_u16,
                                    double& out_min_d, double& out_max_d,
                                    size_t min_valid_pixels) {
  uint16_t* dp_u16 = depth_u16.Data<uint16_t>();
  const float* vd = verified_depth.Data<float>();
  const size_t grid_n = depth_u16.Pixels();
  std::vector<double> kept_depths;
  kept_depths.reserve(grid_n);
  for (size_t k = 0; k < grid_n; ++k) {
    if (dp_u16[k] != 0 && std::isfinite(vd[k]) && vd[k] > 0.0f)
      kept_depths.push_back(double(vd[k]));
  }
  if (kept_depths.size() >= min_valid_pixels && !kept_depths.empty()) {
    auto q_at = [&](double q) -> double {
      const size_t idx = std::min(
          kept_depths.size() - 1,
          size_t(std::floor(q * double(kept_depths.size() - 1))));
      std::nth_element(kept_depths.begin(), kept_depths.begin() + ptrdiff_t(idx),
                       kept_depths.end());
      return kept_depths[idx];
    };
    const double min_d = std::max(0.05, q_at(0.001));
    const double max_d = std::max(min_d + 1e-3, q_at(0.999));
    const double denom = std::max(max_d - min_d, 1e-6);
    out_min_d = min_d;
    out_max_d = max_d;
    for (size_t k = 0; k < grid_n; ++k) {
      if (dp_u16[k] != 0 && std::isfinite(vd[k]) && vd[k] > 0.0f) {
        const double clamped = std::clamp(double(vd[k]), min_d, max_d);
        const double normalized = 0.02 + 0.98 * ((clamped - min_d) / denom);
        dp_u16[k] = uint16_t(std::clamp(std::lround(normalized * 65535.0), 1311L, 65535L));
      } else {
        dp_u16[k] = 0;
      }
    }
  } else {
    std::memset(dp_u16, 0, grid_n * sizeof(uint16_t));
    out_min_d = 0.0;
    out_max_d = 0.0;
  }
}
Image BuildFullResSkyRimMask(ImageView full_mask, int radius) {
  if (full_mask.Empty() || radius <= 0)
    return {};
  if (full_mask.type != PixelType::U8 || full_mask.channels != 1)
    throw std::runtime_error("BuildFullResSkyRimMask: full_mask must be 1-channel U8");
  const size_t n = full_mask.Pixels();
  if (std::memchr(full_mask.TypedData<uint8_t>(), 128, n) == nullptr)
    return {};
  const int w = full_mask.width, h = full_mask.height;
  radius = std::min(radius, std::max(w, h));
  std::vector<uint8_t> row_has_sky(static_cast<size_t>(h), 0);
  int min_sky_y = h, max_sky_y = -1;
  for (int y = 0; y < h; ++y) {
    if (std::memchr(full_mask.Row<uint8_t>(y), 128, size_t(w)) != nullptr) {
      row_has_sky[size_t(y)] = 1;
      if (min_sky_y == h)
        min_sky_y = y;
      max_sky_y = y;
    }
  }
  if (max_sky_y < min_sky_y)
    return {};
  const int y_lo = std::max(0, min_sky_y - radius);
  const int y_hi = std::min(h - 1, max_sky_y + radius);
  const int band_h = y_hi - y_lo + 1;
  std::vector<uint8_t> horiz(size_t(band_h) * size_t(w), 0);
  for (int y = min_sky_y; y <= max_sky_y; ++y) {
    if (!row_has_sky[size_t(y)])
      continue;
    const uint8_t* srow = full_mask.Row<uint8_t>(y);
    uint8_t* hrow = horiz.data() + size_t(y - y_lo) * size_t(w);
    int dist = radius + 1;
    for (int x = 0; x < w; ++x) {
      if (srow[x] == 128)
        dist = 0;
      else if (dist <= radius)
        ++dist;
      if (dist <= radius)
        hrow[x] = 255;
    }
    dist = radius + 1;
    for (int x = w - 1; x >= 0; --x) {
      if (srow[x] == 128)
        dist = 0;
      else if (dist <= radius)
        ++dist;
      if (dist <= radius)
        hrow[x] = 255;
    }
  }
  // Row-wise vertical dilation only across rows within +/- radius of at least one sky row.
  std::vector<uint8_t> row_active(static_cast<size_t>(band_h), 0);
  int active_cnt = 0;
  for (int y = y_lo; y <= y_hi; ++y) {
    const int enter = y + radius;
    const int leave = y - radius - 1;
    if (y == y_lo) {
      for (int yy = std::max(0, y_lo - radius); yy <= std::min(h - 1, y_lo + radius); ++yy)
        active_cnt += row_has_sky[size_t(yy)];
    } else {
      if (enter < h)
        active_cnt += row_has_sky[size_t(enter)];
      if (leave >= 0)
        active_cnt -= row_has_sky[size_t(leave)];
    }
    if (active_cnt > 0)
      row_active[size_t(y - y_lo)] = 1;
  }
  Image out = Image::Create(w, h, 1, PixelType::U8, true);
  std::vector<int> dist_col(static_cast<size_t>(w), radius + 1);
  bool prev_active = false;
  for (int y = y_lo; y <= y_hi; ++y) {
    const bool act = row_active[size_t(y - y_lo)] != 0;
    if (!act) {
      prev_active = false;
      continue;
    }
    if (!prev_active)
      std::fill(dist_col.begin(), dist_col.end(), radius + 1);
    prev_active = true;
    const uint8_t* hrow = horiz.data() + size_t(y - y_lo) * size_t(w);
    uint8_t* orow = out.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      if (hrow[x])
        dist_col[size_t(x)] = 0;
      else if (dist_col[size_t(x)] <= radius)
        ++dist_col[size_t(x)];
      if (dist_col[size_t(x)] <= radius)
        orow[x] = 255;
    }
  }
  prev_active = false;
  for (int y = y_hi; y >= y_lo; --y) {
    const bool act = row_active[size_t(y - y_lo)] != 0;
    if (!act) {
      prev_active = false;
      continue;
    }
    if (!prev_active)
      std::fill(dist_col.begin(), dist_col.end(), radius + 1);
    prev_active = true;
    const uint8_t* hrow = horiz.data() + size_t(y - y_lo) * size_t(w);
    uint8_t* orow = out.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      if (hrow[x])
        dist_col[size_t(x)] = 0;
      else if (dist_col[size_t(x)] <= radius)
        ++dist_col[size_t(x)];
      if (dist_col[size_t(x)] <= radius)
        orow[x] = 255;
    }
  }
  return out;
}
Image BuildLasSolidGrid(const Image* las_depth, const Image* metric_depth,
                        const Image& geo_invalid, double focal_px, ImageView rgb_blind) {
  const bool has_las = las_depth && !las_depth->Empty();
  const bool has_md = metric_depth && !metric_depth->Empty();
  const bool has_inv = !geo_invalid.Empty();
  const bool has_blind = !rgb_blind.Empty();
  if (has_las && (las_depth->type != PixelType::F32 || las_depth->channels != 1))
    throw std::runtime_error("BuildLasSolidGrid: las_depth must be 1-channel F32");
  if (has_md && (metric_depth->type != PixelType::F32 || metric_depth->channels != 1))
    throw std::runtime_error("BuildLasSolidGrid: metric_depth must be 1-channel F32");
  if (has_inv && (geo_invalid.type != PixelType::U8 || geo_invalid.channels != 1))
    throw std::runtime_error("BuildLasSolidGrid: geo_invalid must be 1-channel U8");
  if (has_blind && (rgb_blind.type != PixelType::U8 || rgb_blind.channels != 1))
    throw std::runtime_error("BuildLasSolidGrid: rgb_blind must be 1-channel U8");

  const int w = has_las ? las_depth->width : (has_md ? metric_depth->width : geo_invalid.width);
  const int h = has_las ? las_depth->height : (has_md ? metric_depth->height : geo_invalid.height);
  if (w <= 0 || h <= 0)
    return Image();
  if (has_md && (metric_depth->width != w || metric_depth->height != h))
    throw std::runtime_error("BuildLasSolidGrid: metric_depth dimensions mismatch");
  if (has_inv && (geo_invalid.width != w || geo_invalid.height != h))
    throw std::runtime_error("BuildLasSolidGrid: geo_invalid dimensions mismatch");
  if (has_blind && (rgb_blind.width != w || rgb_blind.height != h))
    throw std::runtime_error("BuildLasSolidGrid: rgb_blind dimensions mismatch");

  const double f_eff = (std::isfinite(focal_px) && focal_px > 0.0)
                           ? focal_px
                           : (0.3125 * double(std::max(w, h)));
  // Projective surface continuity bound up to ~80 deg grazing incidence (tan(80 deg) ~ 5.67),
  // preventing near/mid-range 0.15*d tolerances (e.g. 0.80 m at 5.35 m) from fusing perforated
  // foreground woodwork/lattice with rear walls across depth steps.
  auto proj_cont_tol = [f_eff](float d, double step_px) noexcept -> float {
    return std::min(std::max(0.15f * d, 0.25f),
                    float((5.7 * step_px * double(d)) / f_eff) + 0.08f);
  };

  Image solid = Image::Create(w, h, 1, PixelType::U8, true);
  Image step0_depth_step;
  if (has_las) {
    // 0) Fill isolated 1-px interior LAS scanline pinholes (non-cascading, pure LAS) when >= 5 of
    //    8 neighbors are valid, BOTH orthogonal opposite pairs (L&R AND U&D) bracket the pinhole,
    //    and all valid neighbors lie on one projectively continuous surface.
    Image las_filled = Image::Create(w, h, 1, PixelType::F32, false);
    std::memcpy(las_filled.bytes.data(), las_depth->bytes.data(), las_depth->ByteSize());
    for (int y = 1; y + 1 < h; ++y) {
      const float* r_prev = las_depth->Row<float>(y - 1);
      const float* r_curr = las_depth->Row<float>(y);
      const float* r_next = las_depth->Row<float>(y + 1);
      float* dst_row = las_filled.Row<float>(y);
      for (int x = 1; x + 1 < w; ++x) {
        const float d0 = r_curr[x];
        if (d0 > 0.f && std::isfinite(d0))
          continue;
        const bool has_lr = (r_curr[x - 1] > 0.f && std::isfinite(r_curr[x - 1]) &&
                             r_curr[x + 1] > 0.f && std::isfinite(r_curr[x + 1]));
        const bool has_ud = (r_prev[x] > 0.f && std::isfinite(r_prev[x]) &&
                             r_next[x] > 0.f && std::isfinite(r_next[x]));
        if (!(has_lr && has_ud))
          continue;
        const float* rows[3] = {r_prev, r_curr, r_next};
        int valid_n = 0;
        float d_min = std::numeric_limits<float>::infinity();
        float d_max = 0.f;
        for (int dy = 0; dy < 3; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 1 && dx == 0)
              continue;
            const float dn = rows[dy][x + dx];
            if (dn > 0.f && std::isfinite(dn)) {
              ++valid_n;
              d_min = std::min(d_min, dn);
              d_max = std::max(d_max, dn);
            }
          }
        }
        if (valid_n < 5)
          continue;
        if (d_max - d_min <= proj_cont_tol(d_min, 2.82842712))
          dst_row[x] = 0.5f * (d_min + d_max);
      }
    }

    // 3x3 all-8 projective depth continuity enforces a 1-grid-px margin from every depth edge,
    // fretwork opening, thin wire, foliage discontinuity, and wall-to-glass border. Add a 2nd
    // grid-px guard (3x3 erosion) at close range where a typical dense planar surfel radius
    // (~1.5 cm, half of the 3 cm MaxFootprint cap) exceeds 1 grid px.
    Image las_cont = Image::Create(w, h, 1, PixelType::U8, true);
    step0_depth_step = Image::Create(w, h, 1, PixelType::U8, true);
    for (int y = 1; y + 1 < h; ++y) {
      const float* row_prev = las_filled.Row<float>(y - 1);
      const float* row_curr = las_filled.Row<float>(y);
      const float* row_next = las_filled.Row<float>(y + 1);
      uint8_t* dst_row = las_cont.Row<uint8_t>(y);
      uint8_t* step_row = step0_depth_step.Row<uint8_t>(y);
      for (int x = 1; x + 1 < w; ++x) {
        const float d = row_curr[x];
        if (!(d > 0.f) || !std::isfinite(d))
          continue;
        const float tol_orth = proj_cont_tol(d, 1.0);
        const float tol_diag = proj_cont_tol(d, 1.41421356);
        const float* rows[3] = {row_prev, row_curr, row_next};
        bool continuous = true;
        bool has_depth_step = false;
        for (int dy = 0; dy < 3; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 1 && dx == 0)
              continue;
            const float tol = (dy != 1 && dx != 0) ? tol_diag : tol_orth;
            const float dn = rows[dy][x + dx];
            if (!(dn > 0.f) || !std::isfinite(dn)) {
              continuous = false;
            } else if (std::abs(dn - d) > tol) {
              continuous = false;
              has_depth_step = true;
            }
          }
        }
        if (continuous)
          dst_row[x] = 255;
        else if (has_depth_step)
          step_row[x] = 255;
      }
    }
    const Image las_eroded3 =
        Erode(las_cont, 3, 3, MorphShape::Rect, BorderMode::Constant, 0.0);
    const float close_overhang_d = float(0.015 * f_eff);
    for (int y = 0; y < h; ++y) {
      const uint8_t* c_row = las_cont.Row<uint8_t>(y);
      const uint8_t* e_row = las_eroded3.Row<uint8_t>(y);
      const float* d_row = las_filled.Row<float>(y);
      uint8_t* dst_row = solid.Row<uint8_t>(y);
      uint8_t* step_row = step0_depth_step.Row<uint8_t>(y);
      for (int x = 0; x < w; ++x) {
        if (!c_row[x])
          continue;
        const float d = d_row[x];
        bool require_eroded3 = (d < close_overhang_d);
        if (!require_eroded3 && !e_row[x]) {
          // Asymmetric foreground-occlusion overhang guard: if a background pixel at depth d lies
          // within 2 grid pixels (5x5) of a significantly closer foreground surface (e.g. rear wall
          // seen through a 3x3-4x4 carved fretwork hole at d >= close_overhang_d), require the
          // 2-grid-px eroded margin so foreground splats are not rewarded by alpha>=0.98 to seal
          // the perforation, while isolated foreground pillars (no closer neighbor) keep 1-px rims.
          const int wy0 = std::max(0, y - 2), wy1 = std::min(h - 1, y + 2);
          const int wx0 = std::max(0, x - 2), wx1 = std::min(w - 1, x + 2);
          for (int wy = wy0; wy <= wy1 && !require_eroded3; ++wy) {
            const float* wrow = las_filled.Row<float>(wy);
            for (int wx = wx0; wx <= wx1; ++wx) {
              const float dq = wrow[wx];
              if (dq > 0.f && std::isfinite(dq) && d > dq + proj_cont_tol(dq, 2.0)) {
                require_eroded3 = true;
                break;
              }
            }
          }
        }
        if (!require_eroded3 || e_row[x])
          dst_row[x] = 255;
        else
          step_row[x] = 255;
      }
    }
  }

  if (!has_las || !has_md)
    return solid;

  // 1) Aligned metric_depth smoothness in 3x3, then erode 3x3 to keep a 2-grid-pixel safety margin
  //    from every foreground/background depth step, pole, wire, and foliage silhouette.
  Image md_smooth = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 1; y + 1 < h; ++y) {
    const float* md_prev = metric_depth->Row<float>(y - 1);
    const float* md_curr = metric_depth->Row<float>(y);
    const float* md_next = metric_depth->Row<float>(y + 1);
    const uint8_t* inv_prev = has_inv ? geo_invalid.Row<uint8_t>(y - 1) : nullptr;
    const uint8_t* inv_curr = has_inv ? geo_invalid.Row<uint8_t>(y) : nullptr;
    const uint8_t* inv_next = has_inv ? geo_invalid.Row<uint8_t>(y + 1) : nullptr;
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

  // 2) Integral images of depth-consistent LAS hits (|las - md| <= max(0.25 * md, 0.20 m)) and
  //    their summed LiDAR depth (for scale-drift-invariant local foreground plane estimation).
  const size_t sat_w = size_t(w + 1);
  std::vector<int32_t> sat(size_t(h + 1) * sat_w, 0);
  std::vector<double> sat_ld(size_t(h + 1) * sat_w, 0.0);
  for (int y = 0; y < h; ++y) {
    const float* las_row = las_depth->Row<float>(y);
    const float* md_row = metric_depth->Row<float>(y);
    const uint8_t* inv_row = has_inv ? geo_invalid.Row<uint8_t>(y) : nullptr;
    const int32_t* prev_sat = sat.data() + size_t(y) * sat_w;
    int32_t* curr_sat = sat.data() + size_t(y + 1) * sat_w;
    const double* prev_sat_ld = sat_ld.data() + size_t(y) * sat_w;
    double* curr_sat_ld = sat_ld.data() + size_t(y + 1) * sat_w;
    int32_t row_sum = 0;
    double row_sum_ld = 0.0;
    for (int x = 0; x < w; ++x) {
      int32_t hit = 0;
      double hit_ld = 0.0;
      if (!(inv_row && inv_row[x])) {
        const float ld = las_row[x];
        const float md = md_row[x];
        if (ld > 0.f && md > 0.f && std::isfinite(ld) && std::isfinite(md) &&
            std::abs(ld - md) <= std::max(0.25f * md, 0.20f)) {
          hit = 1;
          hit_ld = double(ld);
        }
      }
      row_sum += hit;
      row_sum_ld += hit_ld;
      curr_sat[size_t(x + 1)] = prev_sat[size_t(x + 1)] + row_sum;
      curr_sat_ld[size_t(x + 1)] = prev_sat_ld[size_t(x + 1)] + row_sum_ld;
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
  auto box_sum_ld = [&](int x0, int y0, int x1, int y1) -> double {
    const int cx0 = std::clamp(x0, 0, w);
    const int cy0 = std::clamp(y0, 0, h);
    const int cx1 = std::clamp(x1, 0, w);
    const int cy1 = std::clamp(y1, 0, h);
    if (cx1 <= cx0 || cy1 <= cy0)
      return 0.0;
    return sat_ld[size_t(cy1) * sat_w + size_t(cx1)] - sat_ld[size_t(cy0) * sat_w + size_t(cx1)] -
           sat_ld[size_t(cy1) * sat_w + size_t(cx0)] + sat_ld[size_t(cy0) * sat_w + size_t(cx0)];
  };

  // 3) Distance-adaptive strictly-disjoint 4-quadrant LAS enclosure (physical radius 4.5 cm,
  //    clamped to [2, 8] px), guarded by 3x3 pass-through LiDAR ray veto (against the local
  //    LiDAR foreground support plane d_fg_las so single-scale monocular drift on solid walls is
  //    unaffected while carved fretwork / lattice holes with deeper returns stay Transition) and
  //    photometrically-blind unmeasured hole veto.
  for (int y = 0; y < h; ++y) {
    const uint8_t* sm_row = md_smooth_eroded.Row<uint8_t>(y);
    const float* md_row = metric_depth->Row<float>(y);
    const uint8_t* blind_row = has_blind ? rgb_blind.Row<uint8_t>(y) : nullptr;
    const uint8_t* step_row = step0_depth_step.Empty() ? nullptr : step0_depth_step.Row<uint8_t>(y);
    uint8_t* dst_row = solid.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      if (dst_row[x] != 0 || sm_row[x] == 0)
        continue;
      if (step_row && step_row[x] != 0)
        continue;
      if (blind_row && blind_row[x] != 0 && box_sum(x - 1, y - 1, x + 2, y + 2) == 0)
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
      if (tot <= 0 || tot * 5 < bw * bh)
        continue;

      // Estimate the local foreground support plane from the symmetric outer ring excluding the
      // 3x3 center so pass-through rear-wall returns inside a fretwork opening cannot bias
      // d_fg_las upward while keeping exact zero-bias symmetry on slanted solid walls.
      const int c3_cnt = box_sum(x - 1, y - 1, x + 2, y + 2);
      const int ring_cnt = tot - c3_cnt;
      const double sum_all_ld = box_sum_ld(x - r, y - r, x + r + 1, y + r + 1);
      const double sum_c3_ld = box_sum_ld(x - 1, y - 1, x + 2, y + 2);
      const float d_fg_las =
          (ring_cnt > 0) ? float((sum_all_ld - sum_c3_ld) / double(ring_cnt))
                         : float(sum_all_ld / double(tot));
      const float pass_tol = std::min(std::max(0.15f * d_fg_las, 0.25f),
                                      float((5.7 * 2.0 * double(d_fg_las)) / f_eff) + 0.12f);
      const float ld_center = las_depth->Row<float>(y)[x];
      if (ld_center > 0.f &&
          (!std::isfinite(ld_center) || std::abs(ld_center - d_fg_las) > pass_tol))
        continue;

      bool has_passthrough = false;
      const int ny0 = std::max(0, y - 1), ny1 = std::min(h - 1, y + 1);
      const int nx0 = std::max(0, x - 1), nx1 = std::min(w - 1, x + 1);
      for (int ny = ny0; ny <= ny1 && !has_passthrough; ++ny) {
        const float* lrow = las_depth->Row<float>(ny);
        for (int nx = nx0; nx <= nx1; ++nx) {
          const float ldn = lrow[nx];
          if (ldn > 0.f && (!std::isfinite(ldn) || ldn > d_fg_las + pass_tol)) {
            has_passthrough = true;
            break;
          }
        }
      }
      if (has_passthrough)
        continue;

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
  options.max_size = args.Integer("--supervision-max-size", 1024);
  options.boundary = args.Integer("--supervision-boundary", 4);
  options.cache_mb = args.Integer("--supervision-cache-mb", 4096);
  if (!args.Get("--supervision-mask-dir").empty())
    options.mask_dir = args.Path("--supervision-mask-dir");
  if (options.max_size < 128 || options.max_size > 4096 || options.boundary < 1 ||
      options.boundary > 32)
    throw std::runtime_error("Supervision max size must be 128-4096 and boundary 1-32 pixels");
  if (options.cache_mb < 1 || options.cache_mb > 8192)
    throw std::runtime_error("Supervision cache budget must be 1-8192 MiB");
  if (!options.mask_dir.empty() && !fs::is_directory(options.mask_dir))
    throw std::runtime_error("Geometry exclusion mask directory does not exist");
  if (!args.Get("--supervision-models").empty())
    options.geometry_models = args.Path("--supervision-models");
  return options;
}
void ResolveSupervisionModels(SupervisionOptions& options, const fs::path& package) {
  // Without --supervision-models, the model package of the reconstruction.
  if (options.geometry_models.empty())
    options.geometry_models = package;
  const auto manifest = ReadModelManifest(options.geometry_models);
  const bool valid_geo =
      manifest.contains("models") && manifest.at("models").contains("geometry") &&
      manifest.at("models").at("geometry").contains("outputs") &&
      manifest.at("models").at("geometry").at("outputs") ==
          Json{"normal", "logd", "sky", "see_through", "valid", "log_scale"} &&
      manifest.contains("geometry_size") && manifest.at("geometry_size").is_number_integer() &&
      manifest.at("geometry_size").get<int>() >= 64;
  if (!valid_geo)
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Invalid model package");
#else
    throw std::runtime_error(
        "Supervision needs the 6-output geometry engine: " + options.geometry_models.u8string() +
        "; prepare it with run.ps1 prepare-models or pass --supervision-models");
#endif
}
Image BuildSupervisionAllowedMask(const Scene& scene, const fs::path& masks, uint32_t image,
                                  const Camera& camera, const SupervisionOptions& options) {
  return BuildStaticAndAllowedMasks(scene, masks, image, camera, options).allowed;
}
Json SupervisionRequest(const Scene& scene, const Reconstruction& model, const fs::path& masks_dir,
                        const SupervisionOptions& options, bool rolling) {
  Json masks = Json::object(), static_masks = Json::object();
  for (const auto& image : scene.images) {
    if (!model.images[image.id].registered)
      continue;
    static_masks[image.name] = FileMetadata(StaticMaskPath(masks_dir, image.id));
    if (!options.mask_dir.empty()) {
      const fs::path extra_path = ExtraMask(options, image.name);
      if (fs::exists(extra_path))
        masks[image.name] = FileMetadata(extra_path);
    }
  }
  Json request = {{"source", SupervisionSource},
                  {"depth_source", DepthSource},
                  {"depth_alignment", DepthAlignment},
                  {"depth_format", DepthFormat},
                  {"normal_source", NormalSource},
                  {"normal_alignment", NormalAlignment},
                  {"normal_format", NormalFormat},
                  {"photo_input", PhotoInput},
                  {"max_size", options.max_size},
                  {"boundary_pixels", options.boundary},
                  {"sky_boundary_pixels", std::min(options.boundary, 1)},
                  {"exclusion_mask_dir", options.mask_dir.u8string()},
                  {"las_file", FileMetadata(scene.las)},
                  {"static_masks", static_masks},
                  {"exclusion_masks", masks},
                  {"rolling_shutter", rolling},
                  {"dynamic_las_filter_version", DynamicLasFilter::kVersion},
                  {"las_drift_warp_version", LasDriftWarp::kVersion},
                  {"photometric_blind_version", PhotometricBlindVersion},
                  {"las_verification_version", LasVerificationVersion},
                  {"geometry", GeometryIdentity(options.geometry_models)}};
  if (options.crop)
    request["crop_windows"] = {(*options.crop)[0].ToJson(), (*options.crop)[1].ToJson()};
  if (options.fuse_geo_sky) {
    request["geo_sky_fusion"] = {{"enabled", true},
                                 {"version", GeoSkyFusionVersion},
                                 {"min_world_ray_z", GeoSkyMinWorldRayZ},
                                 {"ignore_margin_grid_px", GeoSkyIgnoreMarginGridPx}};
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
                               std::promise<std::shared_ptr<const LasReachData>>* reach_promise,
                               DynamicLasFilter* dynamic_filter, const LasDriftWarp* drift_warp,
                               bool retain_gps_for_dynamic_filter)
    : impl_(std::make_unique<Implementation>(las, header, scratch, cache_mb, model, save_rgb,
                                             reach_promise, dynamic_filter, drift_warp,
                                             retain_gps_for_dynamic_filter)) {}
LasSurfelCache::~LasSurfelCache() = default;
void LasSurfelCache::PrimeDynamicFilterClock(const LasHeader& header,
                                             DynamicLasFilter& filter) const {
  impl_->PrimeDynamicFilterClock(header, filter);
}
void LasSurfelCache::ApplyDynamicFilter(const LasHeader& header, DynamicLasFilter& filter,
                                        bool update_stats, int workers) {
  impl_->ApplyDynamicFilter(header, filter, update_stats, workers);
}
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
    bool save_rgb, std::promise<std::shared_ptr<const LasReachData>>* reach_promise,
    DynamicLasFilter* dynamic_filter, const LasDriftWarp* drift_warp) {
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
                                                     reach_promise, dynamic_filter, drift_warp);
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
  if (dynamic_filter) {
    const auto st = dynamic_filter->Stats();
    proj.dynamic_las_filter = st.ToJson();
    Log("Dynamic LAS filter (" + st.clock_mode + "): culled " +
        std::to_string(st.culled_near_camera) + " near-cam + " +
        std::to_string(st.culled_sync_mask) + " sync-mask / " + std::to_string(st.total_tested) +
        " points");
  }
  // Release LAS GPU buffers and temporary files before TensorRT loads the geometry engine.
  active_cache->Finish();
  owned_cache.reset();
  Log("Supervision LAS depths and normals projected in " + std::to_string(proj.seconds) + " s");
  return proj;
}

int SupervisionGeometryInputSize(const fs::path& geometry_models) {
  const auto manifest = ReadModelManifest(geometry_models);
  if (!manifest.contains("geometry_size"))
    throw std::runtime_error("Model package missing geometry_size");
  const int size = manifest.at("geometry_size").get<int>();
  if (size < 64)
    throw std::runtime_error("Invalid geometry_size in model package");
  return size;
}

namespace {
void PackBinaryMaskBits(ImageView mask, std::vector<uint8_t>& out) {
  const size_t n = mask.Pixels();
  out.assign((n + 7) / 8, 0);
  const uint8_t* src = mask.TypedData<uint8_t>();
  for (size_t i = 0; i < n; ++i)
    if (src[i])
      out[i >> 3] |= uint8_t(1u << (i & 7));
}
Image UnpackBinaryMaskBits(const uint8_t* data, size_t bytes, int w, int h) {
  const size_t n = size_t(w) * size_t(h);
  if (bytes != (n + 7) / 8)
    throw std::runtime_error("Truncated precomputed blind mask record");
  Image out = Image::Create(w, h, 1, PixelType::U8, false);
  uint8_t* dst = out.bytes.data();
  for (size_t i = 0; i < n; ++i)
    dst[i] = (data[i >> 3] & uint8_t(1u << (i & 7))) ? uint8_t(255) : uint8_t(0);
  return out;
}
bool IsJpegExtension(const fs::path& path) {
  std::string ext = path.extension().u8string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return ext == ".jpg" || ext == ".jpeg";
}
}  // namespace

struct SupervisionPhotoSink::Impl {
  fs::path file_path;
  int input_size = 0;
  std::array<Camera, 2> sup_cameras;
  std::vector<SupervisionPrecomputedPhotos::Record> records;
  std::mutex mu;
  std::vector<char> io_buf;
  std::ofstream out;
  uint64_t offset = 0;
  bool finished = false;

  Impl(const fs::path& scratch_file, int geo_input_size, const std::array<Camera, 2>& cams,
       size_t image_count)
      : file_path(scratch_file),
        input_size(geo_input_size),
        sup_cameras(cams),
        records(image_count),
        io_buf(8ULL << 20) {
    fs::create_directories(file_path.parent_path());
    out.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
    out.open(file_path, std::ios::binary | std::ios::trunc);
    if (!out)
      throw std::runtime_error("Cannot create temporary supervision photo cache");
  }
  ~Impl() {
    if (!finished) {
      out.close();
      std::error_code ec;
      fs::remove(file_path, ec);
    }
  }
};

SupervisionPhotoSink::SupervisionPhotoSink(const fs::path& scratch_file, int geo_input_size,
                                           const std::array<Camera, 2>& sup_cameras,
                                           size_t image_count)
    : impl_(std::make_unique<Impl>(scratch_file, geo_input_size, sup_cameras, image_count)) {}
SupervisionPhotoSink::~SupervisionPhotoSink() = default;

void SupervisionPhotoSink::RecordNormalizedRgb(uint32_t image_id, uint32_t camera_id,
                                               ImageView rgb) {
  auto& st = *impl_;
  if (image_id >= st.records.size() || camera_id >= 2)
    throw std::runtime_error("SupervisionPhotoSink index out of range");
  const auto& sc = st.sup_cameras[camera_id];
  const SquareInputTransform transform =
      PlanSquareInputTransform(rgb.width, rgb.height, st.input_size);
  Image prepared_rgb;
  Image rgb_blind;
  if (rgb.width == sc.width && rgb.height == sc.height) {
    SquareInputTransform unused_t;
    prepared_rgb = PrepareSquareModelInput(rgb, st.input_size, unused_t);
    rgb_blind = BuildPhotometricBlindMask(rgb);
  } else if (!transform.letterboxed) {
    Image grid_rgb;
    ResizeDualAreaRgbU8(rgb, st.input_size, st.input_size, sc.width, sc.height, prepared_rgb,
                        grid_rgb);
    rgb_blind = BuildPhotometricBlindMask(grid_rgb);
  } else {
    Image content_rgb, grid_rgb;
    ResizeDualAreaRgbU8(rgb, transform.content_w, transform.content_h, sc.width, sc.height,
                        content_rgb, grid_rgb);
    prepared_rgb = Image::Create(st.input_size, st.input_size, 3, PixelType::U8, false);
    std::memset(prepared_rgb.bytes.data(), 128, prepared_rgb.bytes.size());
    const size_t row_bytes = size_t(transform.content_w) * 3;
    for (int y = 0; y < transform.content_h; ++y)
      std::memcpy(prepared_rgb.Row<uint8_t>(transform.pad_y + y) + size_t(transform.pad_x) * 3,
                  content_rgb.Row<uint8_t>(y), row_bytes);
    rgb_blind = BuildPhotometricBlindMask(grid_rgb);
  }
  std::vector<uint8_t> packed_blind;
  PackBinaryMaskBits(rgb_blind, packed_blind);
  RecordPrecomputed(image_id, transform, prepared_rgb.View(), packed_blind, sc.width, sc.height);
}

void SupervisionPhotoSink::RecordPrecomputed(uint32_t image_id,
                                             const SquareInputTransform& transform,
                                             ImageView prepared_rgb,
                                             const std::vector<uint8_t>& packed_blind, int grid_w,
                                             int grid_h) {
  auto& st = *impl_;
  if (image_id >= st.records.size())
    throw std::runtime_error("SupervisionPhotoSink index out of range");
  const size_t expected_prep_bytes =
      size_t(st.input_size) * size_t(st.input_size) * 3u;
  if (prepared_rgb.Empty() || prepared_rgb.type != PixelType::U8 || prepared_rgb.channels != 3 ||
      prepared_rgb.width != st.input_size || prepared_rgb.height != st.input_size ||
      prepared_rgb.ByteSize() != expected_prep_bytes)
    throw std::runtime_error("SupervisionPhotoSink received invalid prepared_rgb");

  int resolved_w = grid_w;
  int resolved_h = grid_h;
  if (resolved_w <= 0 || resolved_h <= 0) {
    for (int c = 0; c < 2; ++c) {
      const size_t n_px =
          size_t(st.sup_cameras[size_t(c)].width) * size_t(st.sup_cameras[size_t(c)].height);
      if (n_px > 0 && (n_px + 7u) / 8u == packed_blind.size()) {
        resolved_w = st.sup_cameras[size_t(c)].width;
        resolved_h = st.sup_cameras[size_t(c)].height;
        break;
      }
    }
    if (resolved_w <= 0 || resolved_h <= 0)
      throw std::runtime_error("SupervisionPhotoSink packed_blind size does not match cameras");
  } else {
    const size_t n_px = size_t(resolved_w) * size_t(resolved_h);
    if ((n_px + 7u) / 8u != packed_blind.size())
      throw std::runtime_error("SupervisionPhotoSink packed_blind byte count mismatch");
  }

  std::lock_guard<std::mutex> lock(st.mu);
  const uint64_t rec_off = st.offset;
  st.out.write(reinterpret_cast<const char*>(prepared_rgb.data),
               std::streamsize(expected_prep_bytes));
  if (!packed_blind.empty())
    st.out.write(reinterpret_cast<const char*>(packed_blind.data()),
                 std::streamsize(packed_blind.size()));
  if (!st.out)
    throw std::runtime_error("Cannot write temporary supervision photo cache");
  st.offset += uint64_t(expected_prep_bytes) + uint64_t(packed_blind.size());
  st.records[image_id] = {rec_off,
                          uint32_t(expected_prep_bytes),
                          uint32_t(packed_blind.size()),
                          resolved_w,
                          resolved_h,
                          transform,
                          true};
}

SupervisionPrecomputedPhotos SupervisionPhotoSink::Finish() {
  auto& st = *impl_;
  std::lock_guard<std::mutex> lock(st.mu);
  st.out.close();
  if (!st.out)
    throw std::runtime_error("Incomplete temporary supervision photo cache write");
  st.finished = true;
  SupervisionPrecomputedPhotos res;
  res.file_path = st.file_path;
  res.input_size = st.input_size;
  res.records = std::move(st.records);
  return res;
}

Json ExportSupervision(const Scene& scene, const Reconstruction& model, const fs::path& masks_dir,
                       const fs::path& output, const SupervisionOptions& options,
                       const ShutterMotion* motion, LasSurfelCache* surfel_cache,
                       const std::function<std::optional<RoiCropBox>()>& roi_provider,
                       SupervisionLasProjections* precomputed_las,
                       const SupervisionPrecomputedPhotos* precomputed_photos, int workers,
                       const DynamicLasFilter* dynamic_filter) {
  const auto started = Clock::now();
  const auto request = SupervisionRequest(scene, model, masks_dir, options, motion != nullptr);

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

  std::vector<Json> rows(model.images.size());
  auto geometry = std::make_unique<Models>(options.geometry_models);
  auto estimator = std::make_unique<MonocularEstimator>(*geometry);
  Json lenses = Json::array();
  uint64_t depth_pixels = 0, normal_pixels = 0;
  uint64_t sky_promoted_pixels = 0, sky_total_pixels = 0, sky_promoted_images = 0;
  uint64_t solid_keep_pixels = 0, transition_keep_pixels = 0, see_through_transition_pixels = 0;
  uint64_t oob_ignored_pixels = 0, oob_ignored_images = 0;
  uint64_t oob_demoted_pixels = 0, oob_demoted_images = 0;
  uint64_t dyn_masked_pixels_total = 0, dyn_masked_images = 0;
  size_t done = 0;
  size_t max_grid_pixels = 0;
  for (uint32_t cid = 0; cid < model.cameras.size(); ++cid) {
    const auto cam = MapCamera(model.cameras[cid], options.max_size);
    max_grid_pixels = std::max(max_grid_pixels, size_t(cam.width) * size_t(cam.height));
  }
  const HardwareProfile hw = RefreshHardwareProfile();
  const int eff_workers = workers > 0 ? std::clamp(workers, 1, 128) : hw.AutoWorkers();
  const uint64_t write_pool_budget_bytes =
      std::min<uint64_t>(hw.HostCacheBudgetBytes() / 2, 16ULL << 30);
  const size_t est_worker_bytes = std::max<size_t>(1, max_grid_pixels) * 140ULL;
  const int mem_worker_cap =
      std::max(1, int(write_pool_budget_bytes / std::max<size_t>(est_worker_bytes, 1)));
  const int hw_write_workers = std::clamp(eff_workers, 4, 32);
  const int write_workers = std::clamp(std::min(hw_write_workers, mem_worker_cap), 1, 32);
  const size_t max_pending_writes =
      std::clamp(size_t(write_workers) * 2, size_t(2), size_t(64));
  // Lens plans must outlive write_pool even during exception unwinding.
  std::array<std::optional<MonocularLens>, 2> lens_plans;
  SupervisionWritePool write_pool(write_workers, max_pending_writes);
  double estimate_seconds = 0, write_wait_seconds = 0, load_wait_seconds = 0;
  auto consume_written = [&](WrittenSupervision&& written) {
    depth_pixels += written.row.at("depth_pixels").get<uint64_t>();
    normal_pixels += written.row.at("normal_pixels").get<uint64_t>();
    sky_promoted_pixels += written.sky_promoted_pixels;
    oob_ignored_pixels += written.oob_ignored_pixels;
    oob_demoted_pixels += written.oob_demoted_pixels;
    solid_keep_pixels += written.solid_keep_pixels;
    transition_keep_pixels += written.transition_keep_pixels;
    see_through_transition_pixels += written.see_through_transition_pixels;
    sky_total_pixels += written.sky_total_pixels;
    if (written.sky_promoted_pixels > 0)
      ++sky_promoted_images;
    if (written.oob_ignored_pixels > 0)
      ++oob_ignored_images;
    if (written.oob_demoted_pixels > 0)
      ++oob_demoted_images;
    if (written.dyn_masked_pixels > 0) {
      dyn_masked_pixels_total += written.dyn_masked_pixels;
      ++dyn_masked_images;
    }
    rows[written.id] = std::move(written.row);
    ++done;
    if (done % 16 == 0 || done == model.Registered())
      Log("Supervision: " + std::to_string(done) + "/" + std::to_string(model.Registered()) +
          " images, " + std::to_string(Seconds(started)) + " s");
  };
  struct LoadedInput {
    Image allowed;
    Image full_mask;
    Image raw_ignore_grid;
    int static_pixels = 0;
    Image prepared_rgb;
    SquareInputTransform transform;
    Image rgb_blind;
    Image las_depth;
    std::vector<uint32_t> las_normal_codes;
  };
  const int geo_input_size = estimator->InputSize();
  const int load_workers = std::clamp(eff_workers / 2, 4, 16);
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
    lens = PlanMonocularLens(model.cameras[cid], camera, geo_input_size);
    lenses.push_back({{"camera", cid}, {"plan", lens->ToJson()}});

    struct InputSlot {
      bool ready = false;
      LoadedInput data;
    };
    class BoundedInputLoader {
     public:
      BoundedInputLoader(
          size_t count, size_t max_in_flight, int workers,
          const std::function<LoadedInput(size_t, std::ifstream&, std::ifstream&,
                                          std::vector<uint8_t>&)>& load_fn,
          const fs::path& proj_path, const fs::path& photo_cache_path)
          : max_in_flight_(std::max<size_t>(1, max_in_flight)), slots_(count) {
        const int n = std::clamp(workers, 1, int(std::max<size_t>(1, count)));
        threads_.reserve(size_t(n));
        for (int t = 0; t < n; ++t) {
          threads_.emplace_back([this, load_fn, proj_path, photo_cache_path] {
            std::vector<char> las_io(4ULL << 20);
            std::ifstream las_in;
            las_in.rdbuf()->pubsetbuf(las_io.data(), std::streamsize(las_io.size()));
            if (!proj_path.empty())
              las_in.open(proj_path, std::ios::binary);
            std::vector<char> photo_io(4ULL << 20);
            std::ifstream photo_in;
            photo_in.rdbuf()->pubsetbuf(photo_io.data(), std::streamsize(photo_io.size()));
            if (!photo_cache_path.empty())
              photo_in.open(photo_cache_path, std::ios::binary);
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
                LoadedInput loaded = load_fn(idx, las_in, photo_in, packed_buf);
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

    const bool fuse_sky = options.fuse_geo_sky;
    const bool write_mask = fuse_sky || options.ignore_out_of_box;
    const bool has_dyn_mask_sync =
        dynamic_filter && dynamic_filter->IsPrimed() && dynamic_filter->DynamicClusterCount() > 0;
    const fs::path precomp_photo_path =
        (precomputed_photos && precomputed_photos->input_size == geo_input_size)
            ? precomputed_photos->file_path
            : fs::path{};
    const SquareInputTransform full_cam_transform =
        PlanSquareInputTransform(model.cameras[cid].width, model.cameras[cid].height, geo_input_size);
    const size_t max_in_flight =
        std::min(std::max<size_t>(8, size_t(load_workers) + 2),
                 std::max<size_t>(2, size_t(write_workers) * 2));
    BoundedInputLoader loader(
        images.size(), max_in_flight, load_workers,
        [&](size_t k, std::ifstream& las_in, std::ifstream& photo_in,
            std::vector<uint8_t>& packed_buf) {
          const uint32_t id = images[k];
          auto masks =
              BuildStaticAndAllowedMasks(scene, masks_dir, id, camera, options, has_dyn_mask_sync);
          const int static_count = int(CountNonZero(masks.static_mask));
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
          SquareInputTransform transform;
          Image prepared_rgb;
          Image rgb_blind;
          const bool use_precomp =
              precomputed_photos && precomputed_photos->input_size == geo_input_size &&
              id < precomputed_photos->records.size() && precomputed_photos->records[id].valid &&
              precomputed_photos->records[id].grid_w == w &&
              precomputed_photos->records[id].grid_h == h;
          if (use_precomp) {
            const auto& prec = precomputed_photos->records[id];
            if (!photo_in.is_open()) {
              photo_in.open(precomputed_photos->file_path, std::ios::binary);
              if (!photo_in)
                throw std::runtime_error("Cannot read temporary supervision photo cache");
            }
            photo_in.clear();
            photo_in.seekg(std::streamoff(prec.offset), std::ios::beg);
            prepared_rgb = Image::Create(geo_input_size, geo_input_size, 3, PixelType::U8, false);
            if (prec.prepared_bytes != prepared_rgb.bytes.size() ||
                !photo_in.read(reinterpret_cast<char*>(prepared_rgb.bytes.data()),
                               std::streamsize(prec.prepared_bytes)))
              throw std::runtime_error("Truncated precomputed supervision RGB record");
            packed_buf.resize(prec.blind_bytes);
            if (prec.blind_bytes > 0 &&
                !photo_in.read(reinterpret_cast<char*>(packed_buf.data()),
                               std::streamsize(prec.blind_bytes)))
              throw std::runtime_error("Truncated precomputed supervision blind mask record");
            rgb_blind = UnpackBinaryMaskBits(packed_buf.data(), prec.blind_bytes, w, h);
            transform = prec.transform;
          } else {
            const fs::path photo_path = output / "images" / fs::u8path(scene.images[id].name);
            const bool can_half_idct =
                IsJpegExtension(photo_path) &&
                model.cameras[cid].width >= 2 * std::max(geo_input_size, w) &&
                model.cameras[cid].height >= 2 * std::max(geo_input_size, h);
            Image photo = ReadImage(
                photo_path, can_half_idct ? ImageReadMode::ColorHalfRgb : ImageReadMode::ColorRgb);
            const int expect_w =
                can_half_idct ? (model.cameras[cid].width + 1) / 2 : model.cameras[cid].width;
            const int expect_h =
                can_half_idct ? (model.cameras[cid].height + 1) / 2 : model.cameras[cid].height;
            if (photo.Empty() || std::abs(photo.width - expect_w) > (can_half_idct ? 1 : 0) ||
                std::abs(photo.height - expect_h) > (can_half_idct ? 1 : 0))
              throw std::runtime_error("Delivered image missing or differs from model camera: " +
                                       scene.images[id].name);
            if (can_half_idct) {
              transform = full_cam_transform;
              if (!transform.letterboxed) {
                prepared_rgb = Resize(photo, geo_input_size, geo_input_size, ResizeMode::Area);
              } else {
                const Image resized =
                    Resize(photo, transform.content_w, transform.content_h, ResizeMode::Area);
                prepared_rgb =
                    Image::Create(geo_input_size, geo_input_size, 3, PixelType::U8, false);
                std::memset(prepared_rgb.bytes.data(), 128, prepared_rgb.bytes.size());
                const size_t row_bytes = size_t(transform.content_w) * 3;
                for (int y = 0; y < transform.content_h; ++y)
                  std::memcpy(prepared_rgb.Row<uint8_t>(transform.pad_y + y) +
                                  size_t(transform.pad_x) * 3,
                              resized.Row<uint8_t>(y), row_bytes);
              }
            } else {
              prepared_rgb = PrepareSquareModelInput(photo, geo_input_size, transform);
            }
            if (photo.width == w && photo.height == h) {
              rgb_blind = BuildPhotometricBlindMask(photo);
            } else {
              const Image grid_rgb = Resize(photo, w, h, ResizeMode::Area);
              rgb_blind = BuildPhotometricBlindMask(grid_rgb);
            }
          }
          return LoadedInput{std::move(masks.allowed),     std::move(masks.full_mask),
                             std::move(masks.raw_ignore_grid), static_count,
                             std::move(prepared_rgb),      transform,
                             std::move(rgb_blind),         std::move(las_depth),
                             std::move(las_normal_codes)};
        },
        las_proj_path, precomp_photo_path);
    {
      std::set<fs::path> created_dirs;
      for (const uint32_t id : images) {
        const auto d_rel = fs::u8path(scene.images[id].name + kSupervisionDepthExt);
        const auto d_dir = (output / kBundleDepthDir / d_rel).parent_path();
        if (created_dirs.insert(d_dir).second)
          fs::create_directories(d_dir);
        const auto n_rel = fs::u8path(scene.images[id].name + kSupervisionNormalExt);
        const auto n_dir = (output / kBundleNormalDir / n_rel).parent_path();
        if (created_dirs.insert(n_dir).second)
          fs::create_directories(n_dir);
        if (write_mask || has_dyn_mask_sync) {
          const auto m_rel = fs::u8path(scene.images[id].name + kBundleMaskExt);
          const auto m_dir = (output / kBundleMaskDir / m_rel).parent_path();
          if (created_dirs.insert(m_dir).second)
            fs::create_directories(m_dir);
        }
      }
    }

    for (size_t idx = 0; idx < images.size(); ++idx) {
      const uint32_t id = images[idx];
      const auto loading = Clock::now();
      auto loaded = loader.Take(idx);
      load_wait_seconds += Seconds(loading);

      const Pose pose = model.images[id].pose;
      const bool rolling_shutter = motion != nullptr;
      const Eigen::Vector3d omega = motion ? motion->rotation[id] : Eigen::Vector3d::Zero();
      const Eigen::Vector3d moved =
          (motion && id < motion->velocity.size())
              ? Eigen::Vector3d(motion->readout[model.images[id].camera] * motion->velocity[id])
              : Eigen::Vector3d(Eigen::Vector3d::Zero());
      const int axis = motion ? motion->axis : 1;
      const auto estimating = Clock::now();
      auto estimate = estimator->Estimate(loaded.prepared_rgb, loaded.transform);
      estimate_seconds += Seconds(estimating);

      const MonocularLens* plan = &*lens;
      const auto& name = scene.images[id].name;
      const auto dp = output / kBundleDepthDir / fs::u8path(name + kSupervisionDepthExt),
                 np = output / kBundleNormalDir / fs::u8path(name + kSupervisionNormalExt);
      const auto dst_mask = output / kBundleMaskDir / fs::u8path(name + kBundleMaskExt);
      const auto waiting = Clock::now();
      write_pool.Enqueue(
          [=, allowed = std::move(loaded.allowed), full_mask = std::move(loaded.full_mask),
           raw_ignore_grid = std::move(loaded.raw_ignore_grid),
           rgb_blind = std::move(loaded.rgb_blind), estimate = std::move(estimate),
           las_depth = std::move(loaded.las_depth),
           las_normal_codes = std::move(loaded.las_normal_codes),
           static_pixels = loaded.static_pixels]() mutable {
            const std::vector<Eigen::Matrix3d> r_neg =
                BuildRollingNegRotations(rolling_shutter ? &omega : nullptr, axis ? h : w);
            Image dyn_ignore_grid;
            uint64_t dyn_masked_full_pixels = 0;
            if (dynamic_filter && dynamic_filter->IsPrimed()) {
              const Image* pre_las_ptr = las_depth.Empty() ? nullptr : &las_depth;
              dyn_ignore_grid = dynamic_filter->BuildDynamicOcclusionGrid(
                  id, plan->grid, pose, rolling_shutter ? &omega : nullptr, axis, pre_las_ptr,
                  rolling_shutter ? &moved : nullptr);
              if (!dyn_ignore_grid.Empty() && CountNonZero(dyn_ignore_grid) > 0) {
                const size_t grid_n = dyn_ignore_grid.Pixels();
                for (size_t k = 0; k < grid_n; ++k) {
                  if (!dyn_ignore_grid.bytes[k])
                    continue;
                  if (!las_depth.Empty())
                    las_depth.Data<float>()[k] = 0.0f;
                  if (!las_normal_codes.empty())
                    las_normal_codes[k] = 0u;
                  if (!raw_ignore_grid.Empty() && k < raw_ignore_grid.Pixels())
                    raw_ignore_grid.bytes[k] = 255;
                }
                const int dyn_k = 2 * std::max(0, options.boundary) + 1;
                const Image dilated_dyn =
                    (dyn_k > 1) ? Dilate(dyn_ignore_grid, dyn_k, dyn_k, MorphShape::Rect,
                                         BorderMode::Constant, 0.0)
                                : dyn_ignore_grid;
                for (size_t k = 0; k < grid_n && k < allowed.Pixels(); ++k) {
                  if (dilated_dyn.bytes[k])
                    allowed.bytes[k] = 0;
                }
                if ((write_mask || has_dyn_mask_sync) && !full_mask.Empty()) {
                  dyn_masked_full_pixels =
                      ApplyIndoorOutOfBoxGridToMask(dyn_ignore_grid, full_mask);
                }
              }
            }
            const Image* las_ptr = las_depth.Empty() ? nullptr : &las_depth;
            const std::vector<uint32_t>* las_norm_ptr =
                las_normal_codes.empty() ? nullptr : &las_normal_codes;
            auto ssi = EncodeSupervisionMaps(*plan, estimate, allowed, las_ptr, las_norm_ptr,
                                             write_mask, rgb_blind);
            Image oob_grid;
            const RoiCropBox* roi_ptr = nullptr;
            bool row_apply_oob = false;
            if (may_apply_oob) {
              const auto& rbox = get_roi();
              if (rbox && rbox->valid) {
                row_apply_oob = true;
                roi_ptr = &(*rbox);
                oob_grid = ComputeOutOfBoxGrid(*plan, pose, r_neg, axis, ssi.metric_depth,
                                               las_ptr, *rbox);
              }
            }
            Image indoor_sky_grid;
            if (!fuse_sky && write_mask) {
              indoor_sky_grid = BuildIndoorSkyIgnoreGrid(
                  *plan, pose, r_neg, axis, ssi.geo_sky, las_ptr, full_mask, raw_ignore_grid);
            }
            bool zeroed_any_depth = false;
            const auto zero_supervision_where = [&](const Image& mask_grid) {
              if (mask_grid.Empty() || CountNonZero(mask_grid) == 0)
                return;
              uint16_t* dp_u16 = ssi.depth_u16.Data<uint16_t>();
              uint8_t* np_u8 = ssi.normal_oct16.Data<uint8_t>();
              const size_t grid_n = mask_grid.Pixels();
              for (size_t k = 0; k < grid_n; ++k) {
                if (mask_grid.bytes[k]) {
                  if (dp_u16[k] != 0)
                    zeroed_any_depth = true;
                  dp_u16[k] = 0;
                  np_u8[2 * k] = kNormalOct16Invalid;
                  np_u8[2 * k + 1] = kNormalOct16Invalid;
                }
              }
            };
            zero_supervision_where(oob_grid);
            zero_supervision_where(indoor_sky_grid);
            if (zeroed_any_depth && !ssi.verified_las_depth.Empty()) {
              RequantizeDepthU16AfterMasking(ssi.verified_las_depth, ssi.depth_u16,
                                             ssi.min_distance, ssi.max_distance);
              ssi.report["min_distance_m"] = ssi.min_distance;
              ssi.report["max_distance_m"] = ssi.max_distance;
              if (ssi.min_distance == 0.0 && ssi.max_distance == 0.0 &&
                  ssi.report.contains("las_alignment") && ssi.report["las_alignment"].is_object()) {
                ssi.report["las_alignment"]["frame_depth_valid"] = false;
                ssi.report["las_alignment"]["verified_las_pixels"] = 0;
                ssi.report["las_alignment"]["blind_bypass_las_pixels"] = 0;
              }
            }
            const auto valid = Counts(ssi.depth_u16, ssi.normal_oct16);
            WriteSupervisionDepthGsd(dp, ssi.depth_u16);
            WriteSupervisionNormalGsn(np, ssi.normal_oct16);
            Json row = {{"image_index", id},
                        {"name", name},
                        {"width", w},
                        {"height", h},
                        {"depth_size", fs::file_size(dp)},
                        {"normal_size", fs::file_size(np)},
                        {"static_pixels", static_pixels},
                        {"depth_pixels", valid.first},
                        {"normal_pixels", valid.second},
                        {"monocular", std::move(ssi.report)}};
            uint64_t sky_promoted = 0, oob_ignored = 0, oob_demoted = 0, solid_keep = 0,
                     transition_keep = 0, see_through_transition = 0, sky_total = 0;
            if (fuse_sky) {
              const Image* oob_ptr = oob_grid.Empty() ? nullptr : &oob_grid;
              const auto counts = FuseGeoSkyMask(
                  *plan, pose, r_neg, axis, ssi.geo_sky, ssi.geo_invalid, ssi.geo_see_through,
                  las_ptr, &ssi.metric_depth, roi_ptr, oob_ptr, raw_ignore_grid,
                  std::move(full_mask), dst_mask, rgb_blind);
              sky_promoted = counts.sky_promoted;
              oob_demoted = counts.oob_demoted;
              solid_keep = counts.solid_keep;
              transition_keep = counts.transition_keep;
              see_through_transition = counts.see_through_transition;
              sky_total = counts.total_pixels;
              row["geo_sky_promoted_pixels"] = sky_promoted;
              row["solid_keep_pixels"] = solid_keep;
              row["transition_keep_pixels"] = transition_keep;
              if (see_through_transition > 0)
                row["see_through_transition_pixels"] = see_through_transition;
              if (row_apply_oob) {
                row["out_of_box_ignored_pixels"] = oob_ignored;
                if (oob_demoted > 0)
                  row["out_of_box_demoted_pixels"] = oob_demoted;
              }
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
              WriteImage(dst_mask, full_mask, 1);
              row["out_of_box_ignored_pixels"] = oob_ignored;
            } else if (dyn_masked_full_pixels > 0 && !full_mask.Empty()) {
              WriteImage(dst_mask, full_mask, 1);
            }
            if (dyn_masked_full_pixels > 0)
              row["dynamic_mask_consistent_pixels"] = dyn_masked_full_pixels;
            return WrittenSupervision{id,
                                      std::move(row),
                                      sky_promoted,
                                      oob_ignored,
                                      oob_demoted,
                                      solid_keep,
                                      transition_keep,
                                      see_through_transition,
                                      sky_total,
                                      dyn_masked_full_pixels};
          },
          consume_written);
      write_wait_seconds += Seconds(waiting);
    }
  }
  const auto waiting_end = Clock::now();
  write_pool.DrainAll(consume_written);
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
    throw std::runtime_error("Supervision has no valid depth or normal pixels");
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
                  {"normal_format", NormalFormat},
                  {"normal_frame", NormalFrame},
                  {"normal_encoding", NormalEncoding},
                  {"invalid_normal", {kNormalOct16Invalid, kNormalOct16Invalid}},
#ifdef GEOSUN_DELIVERY_MODE
                  {"normal_estimator", motion ? "single_readout_line" : "single"},
#else
                  {"normal_estimator", motion ? "ssnet_fisheye_readout_line" : "ssnet_fisheye"},
#endif
                  {"semantic_margin_pixels", options.boundary},
                  {"sky_boundary_pixels", std::min(options.boundary, 1)},
                  {"geometry_model", request.at("geometry")},
                  {"lenses", lenses},
                  {"depth_pixels", depth_pixels},
                  {"normal_pixels", normal_pixels},
                  {"images", images},
                  {"inference", geometry_profile},
                  {"timing",
                   {{"las_project_seconds", las_project_seconds},
                    {"geometry_estimate_seconds", estimate_seconds},
                    {"photo_and_mask_wait_seconds", load_wait_seconds},
                    {"result_write_wait_seconds", write_wait_seconds}}},
                  {"seconds", Seconds(started)}};
  if (options.fuse_geo_sky) {
    summary["geo_sky_fusion"] = {
        {"enabled", true},
        {"version", GeoSkyFusionVersion},
        {"min_world_ray_z", GeoSkyMinWorldRayZ},
        {"ignore_margin_grid_px", GeoSkyIgnoreMarginGridPx},
        {"images_promoted", sky_promoted_images},
        {"promoted_pixels", sky_promoted_pixels},
        {"solid_keep_pixels", solid_keep_pixels},
        {"transition_keep_pixels", transition_keep_pixels},
        {"see_through_transition_pixels", see_through_transition_pixels},
        {"total_pixels", sky_total_pixels},
        {"promoted_ratio",
         sky_total_pixels ? double(sky_promoted_pixels) / double(sky_total_pixels) : 0.0}};
  }
  if (options.ignore_out_of_box) {
    summary["out_of_box_ignore"] = {
        {"enabled", apply_oob || !options.fuse_geo_sky},
        {"version", OutOfBoxIgnoreVersion},
        {"outdoor_mask_mode", "exterior_transition_176"},
        {"las_margin_m", OutOfBoxLasMarginM},
        {"depth_margin_m", OutOfBoxDepthMarginM},
        {"min_comp_area", OutOfBoxMinCompArea},
        {"images_ignored", oob_ignored_images},
        {"ignored_pixels", oob_ignored_pixels},
        {"images_demoted", oob_demoted_images},
        {"demoted_pixels", oob_demoted_pixels},
        {"total_pixels", sky_total_pixels},
        {"ignored_ratio",
         sky_total_pixels ? double(oob_ignored_pixels) / double(sky_total_pixels) : 0.0}};
  }
  if (dynamic_filter && dynamic_filter->IsPrimed()) {
    summary["dynamic_mask_consistency"] = {
        {"enabled", true},
        {"dynamic_clusters", dynamic_filter->DynamicClusterCount()},
        {"images_masked", dyn_masked_images},
        {"masked_pixels", dyn_masked_pixels_total}};
  }
  return summary;
}
void CheckSupervision(const fs::path& output, const Reconstruction& model, const Json& photos,
                      const Json& summary, const char* depth_dir, const char* normal_dir) {
  if (summary.value("source", std::string()) != SupervisionSource ||
      summary.value("depth_source", std::string()) != DepthSource ||
      summary.value("normal_source", std::string()) != NormalSource ||
      summary.value("depth_type", std::string()) != DepthType ||
      summary.value("depth_format", std::string()) != DepthFormat ||
      summary.value("normal_format", std::string()) != NormalFormat ||
      summary.value("normal_frame", std::string()) != NormalFrame ||
      summary.at("images").size() != photos.size())
    throw std::runtime_error("Unexpected supervision output contract");
  const char* d_dir = (depth_dir && *depth_dir) ? depth_dir : kBundleDepthDir;
  const char* n_dir = (normal_dir && *normal_dir) ? normal_dir : kBundleNormalDir;
  const int check_workers = std::clamp(ActiveHardwareProfile().AutoWorkers(), 1, 32);
  std::vector<std::pair<uint64_t, uint64_t>> per_image(photos.size(), {0, 0});
  ParallelFor(photos.size(), check_workers, 2, [&](size_t i) {
    const auto& image = photos[i];
    const auto& row = summary.at("images")[i];
    if (row.at("image_index") != image.at("image_index") || row.at("name") != image.at("name"))
      throw std::runtime_error("Supervision image identity differs");
    const auto camera = MapCamera(model.cameras[image.at("camera").get<size_t>()],
                                  summary.at("request").at("max_size"));
    const auto name_str = image.at("name").get<std::string>();
    const auto dp = output / d_dir / fs::u8path(name_str + kSupervisionDepthExt);
    const auto np = output / n_dir / fs::u8path(name_str + kSupervisionNormalExt);
    if (fs::file_size(dp) != row.at("depth_size").get<uint64_t>() ||
        fs::file_size(np) != row.at("normal_size").get<uint64_t>())
      throw std::runtime_error("Supervision file size differs");
    if (row.at("width") != camera.width || row.at("height") != camera.height)
      throw std::runtime_error("Supervision map dimensions differ");
    SupervisionMapHeader d_hdr, n_hdr;
    const auto depth = ReadSupervisionDepthGsd(dp, &d_hdr);
    const auto normal = ReadSupervisionNormalGsn(np, &n_hdr);
    if (depth.type != PixelType::U16 || depth.channels != 1 || normal.type != PixelType::U8 ||
        normal.channels != 2 || depth.width != normal.width || depth.height != normal.height ||
        depth.width != camera.width || depth.height != camera.height)
      throw std::runtime_error("Supervision map dimensions or pixel types differ");
    const auto counts = Counts(depth, normal);
    if (counts.first != d_hdr.valid_pixels || counts.second != n_hdr.valid_pixels ||
        counts.first != row.at("depth_pixels").get<uint64_t>() ||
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

Json CheckSupervisionBundle(const fs::path& output, const Reconstruction& model,
                            const SceneBundle& bundle, const char* depth_dir,
                            const char* normal_dir) {
  const char* d_dir = (depth_dir && *depth_dir) ? depth_dir : kBundleDepthDir;
  const char* n_dir = (normal_dir && *normal_dir) ? normal_dir : kBundleNormalDir;
  const bool has_metric_ranges = (bundle.flags & SceneBundle::kFlagHasMetricDepthRanges) != 0;
  const bool has_depths = (bundle.flags & SceneBundle::kFlagHasDepths) != 0;
  const bool has_normals = (bundle.flags & SceneBundle::kFlagHasNormals) != 0;
  const int check_workers = std::clamp(ActiveHardwareProfile().AutoWorkers(), 1, 32);
  std::vector<std::pair<uint64_t, uint64_t>> per_image(bundle.images.size(), {0, 0});
  ParallelFor(bundle.images.size(), check_workers, 2, [&](size_t i) {
    const auto& rec = bundle.images[i];
    if (rec.camera_id < 1 || size_t(rec.camera_id) > model.cameras.size())
      throw std::runtime_error("Supervision image references invalid camera");
    const auto& camera = model.cameras[size_t(rec.camera_id - 1)];
    const auto dp = output / d_dir / fs::u8path(rec.name + kSupervisionDepthExt);
    const auto np = output / n_dir / fs::u8path(rec.name + kSupervisionNormalExt);
    SupervisionMapHeader d_hdr, n_hdr;
    const auto depth = ReadSupervisionDepthGsd(dp, &d_hdr);
    const auto normal = ReadSupervisionNormalGsn(np, &n_hdr);
    if (depth.type != PixelType::U16 || depth.channels != 1 || normal.type != PixelType::U8 ||
        normal.channels != 2 || depth.width <= 0 || depth.height <= 0 ||
        depth.width != normal.width || depth.height != normal.height ||
        depth.width > camera.width || depth.height > camera.height)
      throw std::runtime_error("Supervision map dimensions or pixel types differ for " + rec.name);
    const double cam_aspect = double(camera.width) / double(camera.height);
    const double map_aspect = double(depth.width) / double(depth.height);
    if (std::abs(map_aspect - cam_aspect) > 0.01 * cam_aspect + 1e-3)
      throw std::runtime_error("Supervision map aspect ratio differs from camera for " + rec.name);
    const auto counts = Counts(depth, normal);
    if (counts.first != d_hdr.valid_pixels || counts.second != n_hdr.valid_pixels)
      throw std::runtime_error("Supervision valid pixel counts differ from header for " + rec.name);
    if (has_metric_ranges) {
      if (!std::isfinite(rec.depth_min_m) || !std::isfinite(rec.depth_max_m))
        throw std::runtime_error("Nonfinite depth range in scene.dat for " + rec.name);
      const bool range_zero = (rec.depth_min_m == 0.0f && rec.depth_max_m == 0.0f);
      const bool range_valid =
          (rec.depth_min_m > 0.0f && rec.depth_max_m >= rec.depth_min_m + 1e-4f);
      if (!range_zero && !range_valid)
        throw std::runtime_error("Invalid metric depth range in scene.dat for " + rec.name);
      if (counts.first > 0 && range_zero)
        throw std::runtime_error("Non-empty depth map has zero scene.dat range for " + rec.name);
      if (counts.first == 0 && range_valid)
        throw std::runtime_error("Empty depth map has non-zero scene.dat range for " + rec.name);
    }
    per_image[i] = counts;
  });
  uint64_t depth_total = 0, normal_total = 0;
  for (const auto& c : per_image) {
    depth_total += c.first;
    normal_total += c.second;
  }
  if ((has_depths && depth_total == 0) || (has_normals && normal_total == 0))
    throw std::runtime_error("Supervision bundle contains zero valid depth or normal pixels");
  return {{"images", bundle.images.size()},
          {"depth_pixels", depth_total},
          {"normal_pixels", normal_total}};
}
}  // namespace geosun
