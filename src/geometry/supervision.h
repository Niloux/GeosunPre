#pragma once
#include "core/image_ops.h"
#include "geometry/model.h"
#include "io/scene.h"
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace geosun {
struct LasReachData;
struct RoiCropBox;
struct SceneBundle;
class DynamicLasFilter;
class LasDriftWarp;
struct SupervisionOptions {
  // Fuse monocular sky into delivered outdoor masks when sky.kept is true.
  bool fuse_geo_sky = false;
  // Zero supervision maps where aligned monocular depth exits the ROI cropbox; on outdoor scenes
  // demote those static pixels from Solid Keep (255) to Transition Keep (192) instead of Ignore (0),
  // while on closed indoor scenes map out-of-box and upper no-LAS sky doorways/windows to 0.
  bool ignore_out_of_box = false;
  int max_size = 1024, boundary = 4;
  int cache_mb = 4096;
  fs::path mask_dir;
  fs::path geometry_models;
  // Cropped delivery: each lens's maps cover this window of its original photos, and the
  // original-size static and exclusion masks are cut to it.
  std::optional<std::array<CropWindow, 2>> crop;
};

class LasSurfelCache {
 public:
  struct Implementation;

  LasSurfelCache(const fs::path& las, const LasHeader& header, const fs::path& scratch,
                 int cache_mb, const Reconstruction* model = nullptr, bool save_rgb = false,
                 std::promise<std::shared_ptr<const LasReachData>>* reach_promise = nullptr,
                 DynamicLasFilter* dynamic_filter = nullptr,
                 const LasDriftWarp* drift_warp = nullptr,
                 bool retain_gps_for_dynamic_filter = false);
  ~LasSurfelCache();
  LasSurfelCache(const LasSurfelCache&) = delete;
  LasSurfelCache& operator=(const LasSurfelCache&) = delete;

  // Probes retained surfel timestamps to lock DynamicLasFilter clock mode once before concurrent
  // filtering in ExportLasPly and ApplyDynamicFilter.
  void PrimeDynamicFilterClock(const LasHeader& header, DynamicLasFilter& filter) const;
  // Filters already-built surfels in place (marking dropped surfels with radius = -1) using
  // retained per-surfel relative GPS timestamp intervals, then removes the temporary file.
  void ApplyDynamicFilter(const LasHeader& header, DynamicLasFilter& filter,
                          bool update_stats = true, int workers = 0);

  void Finish();
  std::shared_ptr<const LasReachData> ReachData() const;
  Implementation& Impl() { return *impl_; }

 private:
  std::unique_ptr<Implementation> impl_;
};
SupervisionOptions ParseSupervisionOptions(const Arguments& args);
// Settles the geometry model package once the command knows its models (given, recorded by the work
// directory, or the default) and checks that it holds the geometry engine.
void ResolveSupervisionModels(SupervisionOptions& options, const fs::path& package);
// Supervision-map camera: the longest side reduced to max_size, never enlarged.
Camera MapCamera(const Camera& source, int max_size);
// Returns the geometry model's square input side (e.g. 1008) from the model package manifest.
int SupervisionGeometryInputSize(const fs::path& geometry_models);
struct LasSlabPlan {
  bool keep_resident = false;
  size_t capacity = 0;
  size_t own_capacity = 0;
};
// Computes the GPU residency byte budget for LAS surfels given `--supervision-cache-mb` and free VRAM.
size_t LasResidentBudgetBytes(int cache_mb, size_t free_bytes);
// Evaluates normal-estimation slab capacities and whether a resident surfel buffer can be kept.
// Returns `keep_resident = false` when post-resident free VRAM < 2 GiB or `max_bin > own_capacity`.
LasSlabPlan EvaluateLasSlabPlan(size_t free_bytes, uint64_t max_bin, bool has_resident);
// Exact separable 2-pass footprint-OR binary mask downsample matching float32 Resize(Area) > 0.
Image DownsampleMaskAnyOr(ImageView mask, int dst_w, int dst_h);
// Upsamples a supervision-grid ignore mask and maps static 255 pixels to 0 (never 128/192).
uint64_t ApplyIndoorOutOfBoxGridToMask(const Image& ignore_grid, Image& full_mask);
// Builds the closed-indoor supervision-grid window/door sky ignore mask (255 = ignore to 0, 0 = keep)
// from upper-hemisphere no-LAS geo_sky components (>= 16 grid pixels after 2-px 0-rim guard and 5x5
// ellipse erosion, without any extra post-CC erosion).
Image BuildIndoorWindowSkyIgnoreGrid(const Camera& source_camera, const Camera& grid_camera,
                                     const Pose& pose, const Image& geo_sky,
                                     const Image* las_depth, const Image& full_mask,
                                     const Image& raw_ignore_grid);
inline constexpr uint8_t kMaskExteriorTransition = 176;

struct OutdoorMaskFusionSummary {
  uint64_t sky_promoted = 0;
  uint64_t oob_demoted = 0;
  uint64_t solid_keep = 0;
  uint64_t transition_keep = 0;
  uint64_t see_through_transition = 0;
  uint64_t total_pixels = 0;
};
// Applies outdoor geo-sky promotion (255 -> 128) and Solid (255) vs In-Box Transition (192) vs
// Exterior OOB Transition (176) band subdivision in place (never writing new 0 holes on outdoor masks).
OutdoorMaskFusionSummary FuseOutdoorMaskInPlace(
    const Camera& source_camera, const Camera& grid_camera, const Pose& pose,
    const Image& geo_sky, const Image& geo_invalid, const Image& geo_see_through,
    const Image* las_depth, const Image* metric_depth, const RoiCropBox* roi_box,
    const Image* oob_grid, const Image& raw_ignore_grid, Image& full_mask,
    ImageView rgb_blind = {});
// Returns true when an outdoor no-LAS shallow below-horizon pixel should stay in 192 (Transition Keep)
// instead of being promoted into 255 (Solid Keep).
bool IsDistantNoLasBelowHorizon(const Pose& pose, const Eigen::Vector3d& world_ray,
                                  float raw_las_depth, bool geo_invalid, float metric_depth,
                                  const RoiCropBox* roi_box);
// Recomputes [p0.1, p99.9] verified LAS depth bounds and requantizes retained non-zero depth_u16
// pixels into [1311, 65535] after masking; zeros entire depth_u16 and bounds when fewer than
// min_valid_pixels remain.
void RequantizeDepthU16AfterMasking(const Image& verified_depth, Image& depth_u16,
                                    double& out_min_d, double& out_max_d,
                                    size_t min_valid_pixels = 256);
// Builds a full-resolution binary rim mask (255 = within `radius` Chebyshev pixels of any sky
// pixel `full_mask == 128`, 0 = outside). Returns an empty image when radius <= 0 or no sky exists.
Image BuildFullResSkyRimMask(ImageView full_mask, int radius);
// Builds the supervision-grid LAS-confirmed solid mask (255 = solid surface, 0 = transition/unconfirmed),
// filling isolated 1-px interior LAS pinholes, applying projective ray-angle surface continuity and
// close-range surfel overhang guards, and bridging close-range sparse LAS projection gaps on smooth
// metric-depth surfaces while rejecting pass-through perforations, photometrically-blind unmeasured
// glare/dark holes, glass panes, depth-discontinuous foliage/wires, and no-LAS areas.
Image BuildLasSolidGrid(const Image* las_depth, const Image* metric_depth,
                        const Image& geo_invalid, double focal_px,
                        ImageView rgb_blind = {});
// Resamples static + optional exclusion masks onto the supervision grid and dilates invalid bands
// identically to ExportSupervision, returning the U8 allowed mask (255 = allowed, 0 = excluded).
Image BuildSupervisionAllowedMask(const Scene& scene, const fs::path& masks, uint32_t image,
                                  const Camera& camera, const SupervisionOptions& options);
// masks is the directory of the selected model's static masks, named by image index.
Json SupervisionRequest(const Scene& scene, const Reconstruction& model, const fs::path& masks,
                        const SupervisionOptions& options, bool rolling = false);
struct SupervisionLasProjections {
  struct Record {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    int width = 0, height = 0;
    bool valid = false;
  };
  fs::path scratch_dir, las_proj_path;
  std::vector<Record> records;
  double seconds = 0.0;
  Json dynamic_las_filter = nullptr;

  SupervisionLasProjections() = default;
  SupervisionLasProjections(const SupervisionLasProjections&) = delete;
  SupervisionLasProjections& operator=(const SupervisionLasProjections&) = delete;
  SupervisionLasProjections(SupervisionLasProjections&& other) noexcept
      : scratch_dir(std::move(other.scratch_dir)),
        las_proj_path(std::move(other.las_proj_path)),
        records(std::move(other.records)),
        seconds(other.seconds),
        dynamic_las_filter(std::move(other.dynamic_las_filter)) {
    other.scratch_dir.clear();
    other.las_proj_path.clear();
  }
  SupervisionLasProjections& operator=(SupervisionLasProjections&& other) noexcept {
    if (this != &other) {
      Cleanup();
      scratch_dir = std::move(other.scratch_dir);
      las_proj_path = std::move(other.las_proj_path);
      records = std::move(other.records);
      seconds = other.seconds;
      dynamic_las_filter = std::move(other.dynamic_las_filter);
      other.scratch_dir.clear();
      other.las_proj_path.clear();
    }
    return *this;
  }
  void Cleanup() {
    if (scratch_dir.empty())
      return;
    std::error_code ec;
    if (!las_proj_path.empty())
      fs::remove(las_proj_path, ec);
    fs::remove(scratch_dir, ec);
    scratch_dir.clear();
    las_proj_path.clear();
  }
  ~SupervisionLasProjections() { Cleanup(); }
};
// Losslessly packs and unpacks a dense (depth_mm, normals) projection frame using bitmasks
// so empty sky/margin pixels do not hit scratch disk.
void PackLasProjectionRecord(const uint16_t* depth_mm, const uint32_t* normals, size_t n,
                             std::vector<uint8_t>& out);
void UnpackLasProjectionRecord(const uint8_t* data, size_t bytes, size_t n, float* depth_m_out,
                               uint32_t* normals_out);
// Pre-projects LAS depths and normals to a temporary scratch file and finishes surfel_cache.
SupervisionLasProjections PrepareSupervisionLasProjections(
    const Scene& scene, const Reconstruction& model, const fs::path& output,
    const SupervisionOptions& options, const ShutterMotion* motion = nullptr,
    LasSurfelCache* surfel_cache = nullptr, bool save_rgb = false,
    std::promise<std::shared_ptr<const LasReachData>>* reach_promise = nullptr,
    DynamicLasFilter* dynamic_filter = nullptr, const LasDriftWarp* drift_warp = nullptr);
// Precomputed (prepared_rgb, bit-packed rgb_blind) scratch records produced while normalized
// delivered RGB buffers are hot in RAM so ExportSupervision avoids re-decoding 12MP JPEGs.
struct SupervisionPrecomputedPhotos {
  struct Record {
    uint64_t offset = 0;
    uint32_t prepared_bytes = 0;
    uint32_t blind_bytes = 0;
    int grid_w = 0, grid_h = 0;
    SquareInputTransform transform;
    bool valid = false;
  };
  fs::path file_path;
  int input_size = 0;
  std::vector<Record> records;

  SupervisionPrecomputedPhotos() = default;
  SupervisionPrecomputedPhotos(const SupervisionPrecomputedPhotos&) = delete;
  SupervisionPrecomputedPhotos& operator=(const SupervisionPrecomputedPhotos&) = delete;
  SupervisionPrecomputedPhotos(SupervisionPrecomputedPhotos&& other) noexcept
      : file_path(std::move(other.file_path)),
        input_size(other.input_size),
        records(std::move(other.records)) {
    other.file_path.clear();
  }
  SupervisionPrecomputedPhotos& operator=(SupervisionPrecomputedPhotos&& other) noexcept {
    if (this != &other) {
      Cleanup();
      file_path = std::move(other.file_path);
      input_size = other.input_size;
      records = std::move(other.records);
      other.file_path.clear();
    }
    return *this;
  }
  void Cleanup() {
    if (file_path.empty())
      return;
    std::error_code ec;
    fs::remove(file_path, ec);
    fs::remove(file_path.parent_path(), ec);
    file_path.clear();
  }
  ~SupervisionPrecomputedPhotos() { Cleanup(); }
};

class SupervisionPhotoSink {
 public:
  SupervisionPhotoSink(const fs::path& scratch_file, int geo_input_size,
                       const std::array<Camera, 2>& sup_cameras, size_t image_count);
  ~SupervisionPhotoSink();
  SupervisionPhotoSink(const SupervisionPhotoSink&) = delete;
  SupervisionPhotoSink& operator=(const SupervisionPhotoSink&) = delete;

  void RecordNormalizedRgb(uint32_t image_id, uint32_t camera_id, ImageView rgb);
  void RecordPrecomputed(uint32_t image_id, const SquareInputTransform& transform,
                         ImageView prepared_rgb, const std::vector<uint8_t>& packed_blind,
                         int grid_w = 0, int grid_h = 0);
  SupervisionPrecomputedPhotos Finish();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Exports sparse verified LAS depth and decoupled OpenCV camera-frame normal maps. With motion,
// LAS pre-projection and ray-based sky/OOB masks evaluate exact rolling-shutter readout lines.
Json ExportSupervision(const Scene& scene, const Reconstruction& model, const fs::path& masks,
                       const fs::path& output, const SupervisionOptions& options,
                       const ShutterMotion* motion = nullptr,
                       LasSurfelCache* surfel_cache = nullptr,
                       const std::function<std::optional<RoiCropBox>()>& roi_provider = {},
                       SupervisionLasProjections* precomputed_las = nullptr,
                       const SupervisionPrecomputedPhotos* precomputed_photos = nullptr,
                       int workers = 0, const DynamicLasFilter* dynamic_filter = nullptr);
// Projects the LAS into every registered image and hands over its single-pass nearest tangent-disk
// ray-distance map (float32, metres, 0 where no LAS record landed) on the MapCamera(max_size) grid,
// with no mask, hole filling or occlusion handling.
void ProjectLasDepths(LasSurfelCache& cache, const LasHeader& header, const Reconstruction& model,
                      const ShutterMotion* motion, int max_size,
                      const std::function<void(uint32_t, Image&&)>& consume);
void CheckSupervision(const fs::path& output, const Reconstruction& model, const Json& photos,
                      const Json& summary, const char* depth_dir = nullptr,
                      const char* normal_dir = nullptr);
// Validates delivery-mode (sidecar-less) supervision PNGs directly against scene.dat metadata.
Json CheckSupervisionBundle(const fs::path& output, const Reconstruction& model,
                            const SceneBundle& bundle, const char* depth_dir,
                            const char* normal_dir);

// Bounded worker pool with single-threaded result consumption and deterministic drain semantics.
template <class T>
class BoundedResultPool {
 public:
  BoundedResultPool(int workers, size_t max_pending)
      : max_pending_(std::max<size_t>(1, max_pending)) {
    const int n = std::max(1, workers);
    threads_.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
      threads_.emplace_back([this] { Loop(); });
  }
  ~BoundedResultPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : threads_)
      if (t.joinable())
        t.join();
  }
  BoundedResultPool(const BoundedResultPool&) = delete;
  BoundedResultPool& operator=(const BoundedResultPool&) = delete;

  template <class Fn, class Consume>
  void Enqueue(Fn&& fn, Consume&& consume) {
    std::unique_lock<std::mutex> lock(mu_);
    while (in_flight_ >= max_pending_ || !completed_.empty() || err_ != nullptr) {
      if (!completed_.empty() || err_ != nullptr) {
        DrainLocked(lock, consume);
        continue;
      }
      cv_space_.wait(lock, [&] {
        return in_flight_ < max_pending_ || !completed_.empty() || err_ != nullptr;
      });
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
      if (in_flight_ == 0 && completed_.empty() && err_ == nullptr)
        break;
      cv_done_.wait(lock, [&] {
        return !completed_.empty() || in_flight_ == 0 || err_ != nullptr;
      });
    }
  }

 private:
  template <class Consume>
  void DrainLocked(std::unique_lock<std::mutex>& lock, Consume&& consume) {
    while (!completed_.empty() || err_ != nullptr) {
      if (err_) {
        auto ex = err_;
        err_ = nullptr;
        lock.unlock();
        std::rethrow_exception(ex);
      }
      std::deque<T> ready;
      ready.swap(completed_);
      lock.unlock();
      for (auto& item : ready)
        consume(std::move(item));
      lock.lock();
    }
  }

  void Loop() {
    for (;;) {
      std::function<T()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_work_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_ && queue_.empty())
          return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      try {
        T res = task();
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
  std::deque<std::function<T()>> queue_;
  std::deque<T> completed_;
  std::vector<std::thread> threads_;
  size_t in_flight_ = 0;
  bool stopping_ = false;
  std::exception_ptr err_;
};
}  // namespace geosun
