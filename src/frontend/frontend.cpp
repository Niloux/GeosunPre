#include "frontend/frontend.h"
#include "core/hardware_profile.h"
#include "core/image_ops.h"
#include "gpu/device.h"
#include "gpu/inference.h"
#include "gpu/nvjpeg_codec.h"
#include "gpu/photometric_norm_cuda.h"
#include "gpu/preprocessing.h"
#include "io/cache.h"
#include "io/raw_jpeg_cache.h"
#include <fstream>
#include <list>
#include <numeric>
#include <set>
#include <unordered_map>
#include <cmath>
#include <cstring>
#include <deque>
#include <future>
#include <functional>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace geosun {
fs::path MaskPath(const fs::path& work, uint32_t id) {
  return MaskCacheFile(work / "cache/masks", id);
}
namespace {
double ExposureDeltaSeconds(const Exposure& a, const Exposure& b) {
  return (a.week - b.week) * 604800. + a.seconds - b.seconds;
}
// A same-lens exposure passed in the opposite travel direction faces the other side: the rig has
// turned half a circle, so the other lens covers what this one saw. On 生产车间 half of these pairs
// shared no reconstructed point. Exposures with no clear motion are kept.
bool FacesAway(const Scene& scene, const std::vector<Eigen::Vector3d>& velocities, uint32_t a,
               uint32_t b) {
  constexpr double moving_m_s = .1;
  const auto &va = velocities[a], &vb = velocities[b];
  return scene.images[a].camera == scene.images[b].camera && va.norm() > moving_m_s &&
         vb.norm() > moving_m_s && va.dot(vb) < -.5 * va.norm() * vb.norm();
}
struct FrontendTiming {
  size_t computed = 0, reused = 0;
  uint64_t nvjpeg_decoded = 0, cpu_fallback_decoded = 0;
  double decode = 0, preprocess = 0, wait = 0, gpu_pipeline = 0, postprocess = 0, write = 0;
  Json Report(Clock::time_point started, Models* models = nullptr) const {
    Json report = {{"computed", computed},
                   {"reused", reused},
                   {"nvjpeg_decoded", nvjpeg_decoded},
                   {"cpu_fallback_decoded", cpu_fallback_decoded},
                   {"seconds", Seconds(started)},
                   {"decode_seconds", decode},
                   {"cpu_preprocess_seconds", preprocess},
                   {"input_wait_seconds", wait},
                   {"gpu_pipeline_host_seconds", gpu_pipeline},
                   {"cpu_postprocess_seconds", postprocess},
                   {"write_seconds", write}};
    if (models)
      report["inference"] = models->Profile();
    return report;
  }
};
bool IsJpegFile(const fs::path& path) {
  std::string ext = path.extension().u8string();
  for (char& ch : ext) {
    if (ch >= 'A' && ch <= 'Z')
      ch = char(ch - 'A' + 'a');
  }
  return ext == ".jpg" || ext == ".jpeg";
}
struct PreparedImage {
  uint32_t id = 0;
  Image rgb, mask, grounding, det_mask;
  std::shared_ptr<HostBuffer> pinned_rgb;
  std::shared_ptr<DeviceBuffer> d_grounding;
  std::shared_ptr<DeviceBuffer> d_feat_rgb;
  uint8_t* d_raw_rgb = nullptr;
  std::unique_ptr<NvJpegPool::SlotGuard> nvjpeg_slot;
  int rgb_width = 0, rgb_height = 0;
  SquareInputTransform grounding_transform;
  double decode = 0, preprocess = 0;
};
class ImageReader {
  const std::vector<Exposure>& images;
  const fs::path work;
  // Square side of the grounding input for the masks; 0 reads the masks instead.
  const int grounding;
  const std::array<Rect, 2> grounding_rois;
  const std::array<Point2i, 2> camera_sizes;
  const std::array<std::array<int, 2>, 2> det_sizes;
  std::unique_ptr<NvJpegPool> nvjpeg_pool;
  size_t max_in_flight = 8;
  std::vector<PreparedImage> slots;
  std::vector<uint8_t> ready_flags;
  std::vector<std::shared_ptr<HostBuffer>> pinned_pool;
  std::vector<std::shared_ptr<DeviceBuffer>> device_pool;
  size_t next_fetch = 0, next_consume = 0;
  bool stopping = false;
  std::exception_ptr error;
  std::mutex mu;
  std::condition_variable cv_work, cv_ready;
  std::vector<std::thread> workers;

  std::shared_ptr<HostBuffer> AcquirePinned(size_t bytes) {
    std::lock_guard<std::mutex> lock(mu);
    for (size_t i = 0; i < pinned_pool.size(); ++i) {
      if (pinned_pool[i] && pinned_pool[i].use_count() == 1 && pinned_pool[i]->bytes >= bytes) {
        auto buf = std::move(pinned_pool[i]);
        pinned_pool.erase(pinned_pool.begin() + std::ptrdiff_t(i));
        return buf;
      }
    }
    return nullptr;
  }

  std::shared_ptr<DeviceBuffer> AcquireDevice(size_t bytes) {
    std::lock_guard<std::mutex> lock(mu);
    for (size_t i = 0; i < device_pool.size(); ++i) {
      if (device_pool[i] && device_pool[i].use_count() == 1 && device_pool[i]->bytes >= bytes) {
        auto buf = std::move(device_pool[i]);
        device_pool.erase(device_pool.begin() + std::ptrdiff_t(i));
        return buf;
      }
    }
    return nullptr;
  }

  PreparedImage LoadOne(const Exposure& record) {
    PreparedImage image;
    image.id = record.id;
    auto started = Clock::now();
    const Rect& roi = grounding_rois[record.camera];
    const bool try_gpu =
        nvjpeg_pool && nvjpeg_pool->GpuAvailable() && IsJpegFile(record.source);
    if (try_gpu) {
      const auto raw_bytes = ReadImageBytesCachedShared(record.source);
      auto slot = std::make_unique<NvJpegPool::SlotGuard>(nvjpeg_pool->AcquireSlot());
      int full_w = 0, full_h = 0;
      uint8_t* d_rgb = nullptr;
      nvjpeg_pool->DecodeToDeviceRgb(**slot, raw_bytes->data(), raw_bytes->size(), full_w, full_h,
                                     d_rgb);
      image.decode = Seconds(started);
      started = Clock::now();
      if (grounding) {
        Rect scaled_roi = roi;
        const Point2i cam_sz = camera_sizes[record.camera];
        if (!scaled_roi.Empty() && cam_sz.x > 0 && cam_sz.y > 0 &&
            (full_w != cam_sz.x || full_h != cam_sz.y)) {
          const double sx = double(full_w) / double(cam_sz.x);
          const double sy = double(full_h) / double(cam_sz.y);
          const int x0 = std::clamp(int(std::lround(roi.x * sx)), 0, full_w - 1);
          const int y0 = std::clamp(int(std::lround(roi.y * sy)), 0, full_h - 1);
          const int rw = std::clamp(int(std::lround(roi.width * sx)), 1, full_w - x0);
          const int rh = std::clamp(int(std::lround(roi.height * sy)), 1, full_h - y0);
          scaled_roi = {x0, y0, rw, rh};
        }
        const int rx = scaled_roi.Empty() ? 0 : scaled_roi.x;
        const int ry = scaled_roi.Empty() ? 0 : scaled_roi.y;
        const int rw = scaled_roi.Empty() ? full_w : scaled_roi.width;
        const int rh = scaled_roi.Empty() ? full_h : scaled_roi.height;
        image.grounding_transform = PlanSquareInputTransform(rw, rh, grounding);
        const size_t out_bytes = size_t(grounding) * size_t(grounding) * 3u;
        auto dbuf = AcquireDevice(out_bytes);
        if (!dbuf) {
          EnsureCudaDeviceOnCurrentThread();
          dbuf = std::make_shared<DeviceBuffer>(out_bytes);
        }
        LaunchCropResizeAreaRgbCuda(
            d_rgb, full_w, full_h, rx, ry, rw, rh, grounding, grounding,
            image.grounding_transform.pad_x, image.grounding_transform.pad_y,
            image.grounding_transform.content_w, image.grounding_transform.content_h, true, false,
            static_cast<uint8_t*>(dbuf->data), slot->Stream());
        SynchronizeStream(slot->Stream());
        image.d_grounding = std::move(dbuf);
        slot.reset();
      } else {
        image.mask = ReadImage(MaskPath(work, record.id), ImageReadMode::Gray);
        int rx0 = 0, ry0 = 0, rw = full_w, rh = full_h;
        if (!roi.Empty()) {
          if (full_w != image.mask.width || full_h != image.mask.height)
            throw std::runtime_error("Mask size differs from photo: " + record.name);
          rx0 = roi.x;
          ry0 = roi.y;
          rw = roi.width;
          rh = roi.height;
          image.mask = Crop(image.mask, roi);
        }
        if (rx0 == 0 && ry0 == 0 && rw == full_w && rh == full_h) {
          SynchronizeStream(slot->Stream());
          image.d_raw_rgb = d_rgb;
          image.nvjpeg_slot = std::move(slot);
        } else {
          const size_t crop_bytes = size_t(rw) * size_t(rh) * 3u;
          auto dbuf = AcquireDevice(crop_bytes);
          if (!dbuf) {
            EnsureCudaDeviceOnCurrentThread();
            dbuf = std::make_shared<DeviceBuffer>(crop_bytes);
          }
          LaunchCropRgbU8Cuda(d_rgb, full_w, full_h, rx0, ry0, rw, rh, false,
                              static_cast<uint8_t*>(dbuf->data), slot->Stream());
          SynchronizeStream(slot->Stream());
          image.d_feat_rgb = std::move(dbuf);
          slot.reset();
        }
        image.rgb_width = rw;
        image.rgb_height = rh;

        const auto& dsz = det_sizes[record.camera];
        if (dsz[0] > 0 && dsz[1] > 0) {
          Image static_bin =
              Image::Create(image.mask.width, image.mask.height, 1, PixelType::U8, false);
          for (size_t i = 0; i < static_bin.bytes.size(); ++i) {
            const uint8_t mv = image.mask.bytes[i];
            static_bin.bytes[i] = (mv == 255 || mv == 64) ? 255 : 0;
          }
          image.det_mask = Resize(static_bin, dsz[0], dsz[1], ResizeMode::Area);
          for (uint8_t& v : image.det_mask.bytes)
            v = v > 0 ? 1 : 0;
        }
      }
      image.preprocess = Seconds(started);
      return image;
    }

    // Keep a margin below the 1.05 direct-resize threshold so half-res rounding cannot flip
    // scaled_roi into letterboxing while MakeMasks expects a direct square grid.
    const bool square_roi =
        roi.Empty() ||
        double(std::max(roi.width, roi.height)) <= 1.04 * double(std::min(roi.width, roi.height));
    const bool use_half =
        grounding > 0 && square_roi && roi.width >= 2 * grounding && roi.height >= 2 * grounding;
    image.rgb = ReadImage(
        record.source, use_half ? ImageReadMode::ColorHalfRgb : ImageReadMode::ColorRgb);
    image.decode = Seconds(started);
    started = Clock::now();
    if (grounding) {
      Rect scaled_roi = roi;
      const Point2i cam_sz = camera_sizes[record.camera];
      if (!scaled_roi.Empty() && cam_sz.x > 0 && cam_sz.y > 0 &&
          (image.rgb.width != cam_sz.x || image.rgb.height != cam_sz.y)) {
        const double sx = double(image.rgb.width) / double(cam_sz.x);
        const double sy = double(image.rgb.height) / double(cam_sz.y);
        const int x0 = std::clamp(int(std::lround(roi.x * sx)), 0, image.rgb.width - 1);
        const int y0 = std::clamp(int(std::lround(roi.y * sy)), 0, image.rgb.height - 1);
        const int rw = std::clamp(int(std::lround(roi.width * sx)), 1, image.rgb.width - x0);
        const int rh = std::clamp(int(std::lround(roi.height * sy)), 1, image.rgb.height - y0);
        scaled_roi = {x0, y0, rw, rh};
      }
      if (scaled_roi.Empty()) {
        image.grounding =
            PrepareSquareModelInput(image.rgb, grounding, image.grounding_transform);
      } else {
        const Image cropped = Crop(image.rgb, scaled_roi);
        image.grounding =
            PrepareSquareModelInput(cropped, grounding, image.grounding_transform);
      }
      image.rgb = {};
    } else {
      image.mask = ReadImage(MaskPath(work, record.id), ImageReadMode::Gray);
      int rx0 = 0, ry0 = 0, rw = image.rgb.width, rh = image.rgb.height;
      if (!roi.Empty()) {
        if (image.rgb.width != image.mask.width || image.rgb.height != image.mask.height)
          throw std::runtime_error("Mask size differs from photo: " + record.name);
        rx0 = roi.x;
        ry0 = roi.y;
        rw = roi.width;
        rh = roi.height;
        image.mask = Crop(image.mask, roi);
      }
      const size_t rgb_bytes = size_t(rw) * size_t(rh) * 3;
      auto buf = AcquirePinned(rgb_bytes);
      if (!buf) {
        EnsureCudaDeviceOnCurrentThread();
        buf = std::make_shared<HostBuffer>(rgb_bytes);
      }
      auto* dst_base = static_cast<uint8_t*>(buf->data);
      const size_t row_bytes = size_t(rw) * 3;
      for (int y = 0; y < rh; ++y)
        std::memcpy(dst_base + size_t(y) * row_bytes,
                    image.rgb.Row<uint8_t>(ry0 + y) + size_t(rx0) * 3, row_bytes);
      image.pinned_rgb = std::move(buf);
      image.rgb_width = rw;
      image.rgb_height = rh;
      image.rgb = {};

      const auto& dsz = det_sizes[record.camera];
      if (dsz[0] > 0 && dsz[1] > 0) {
        Image static_bin =
            Image::Create(image.mask.width, image.mask.height, 1, PixelType::U8, false);
        for (size_t i = 0; i < static_bin.bytes.size(); ++i) {
          const uint8_t mv = image.mask.bytes[i];
          static_bin.bytes[i] = (mv == 255 || mv == 64) ? 255 : 0;
        }
        image.det_mask = Resize(static_bin, dsz[0], dsz[1], ResizeMode::Area);
        for (uint8_t& v : image.det_mask.bytes)
          v = v > 0 ? 1 : 0;
      }
    }
    image.preprocess = Seconds(started);
    return image;
  }

  void WorkerLoop() {
    for (;;) {
      size_t idx = 0;
      {
        std::unique_lock<std::mutex> lock(mu);
        cv_work.wait(lock, [&] {
          return stopping || error != nullptr ||
                 (next_fetch < images.size() && next_fetch < next_consume + max_in_flight);
        });
        if (stopping || error != nullptr || next_fetch >= images.size())
          return;
        idx = next_fetch++;
      }
      try {
        PreparedImage loaded = LoadOne(images[idx]);
        std::lock_guard<std::mutex> lock(mu);
        slots[idx % max_in_flight] = std::move(loaded);
        ready_flags[idx % max_in_flight] = 1;
      } catch (...) {
        std::lock_guard<std::mutex> lock(mu);
        if (!error)
          error = std::current_exception();
      }
      cv_ready.notify_all();
      cv_work.notify_all();
    }
  }

 public:
  ImageReader(const std::vector<Exposure>& records, fs::path path, int grounding_size = 0,
              std::array<Rect, 2> rois = {}, std::array<Point2i, 2> cam_sizes = {},
              std::array<std::array<int, 2>, 2> detector_sizes = {})
      : images(records),
        work(std::move(path)),
        grounding(grounding_size),
        grounding_rois(rois),
        camera_sizes(cam_sizes),
        det_sizes(detector_sizes) {
    const HardwareProfile hw = RefreshHardwareProfile();
    nvjpeg_pool = std::make_unique<NvJpegPool>(hw.NvJpegStreams());
    int n_threads = 1;
    if (nvjpeg_pool->GpuAvailable()) {
      const size_t pool_slots = std::max<size_t>(1, nvjpeg_pool->SlotCount());
      n_threads = std::clamp(int(pool_slots), 1, int(std::max<size_t>(1, images.size())));
      // Keep max_in_flight <= pool_slots for MakeFeatures (which can hold a SlotGuard until Next()).
      max_in_flight = grounding > 0 ? std::max<size_t>(pool_slots, pool_slots + 2) : pool_slots;
    } else {
      const int cpu_io = std::clamp(hw.AutoIoWorkers(), 4, 24);
      n_threads = std::clamp(cpu_io, 1, int(std::max<size_t>(1, images.size())));
      max_in_flight = std::max<size_t>(6, size_t(n_threads) + 2);
    }
    slots.resize(max_in_flight);
    ready_flags.assign(max_in_flight, 0);
    workers.reserve(size_t(n_threads));
    for (int i = 0; i < n_threads; ++i)
      workers.emplace_back([this] { WorkerLoop(); });
  }
  ~ImageReader() {
    {
      std::lock_guard<std::mutex> lock(mu);
      stopping = true;
    }
    cv_work.notify_all();
    for (auto& w : workers)
      if (w.joinable())
        w.join();
    slots.clear();
    device_pool.clear();
    nvjpeg_pool.reset();
  }
  PreparedImage Next() {
    std::unique_lock<std::mutex> lock(mu);
    const size_t slot = next_consume % max_in_flight;
    cv_ready.wait(lock, [&] { return ready_flags[slot] != 0 || error != nullptr; });
    if (error)
      std::rethrow_exception(error);
    PreparedImage out = std::move(slots[slot]);
    slots[slot] = {};
    ready_flags[slot] = 0;
    ++next_consume;
    lock.unlock();
    cv_work.notify_all();
    return out;
  }
  void RecyclePinned(std::shared_ptr<HostBuffer> buf) {
    if (!buf)
      return;
    std::lock_guard<std::mutex> lock(mu);
    if (pinned_pool.size() < max_in_flight + 2)
      pinned_pool.push_back(std::move(buf));
  }
  void RecycleDevice(std::shared_ptr<DeviceBuffer> buf) {
    if (!buf)
      return;
    std::lock_guard<std::mutex> lock(mu);
    if (device_pool.size() < max_in_flight + 2)
      device_pool.push_back(std::move(buf));
  }
  uint64_t GpuDecoded() const noexcept { return nvjpeg_pool ? nvjpeg_pool->GpuDecoded() : 0; }
  uint64_t CpuFallbackDecoded() const noexcept {
    return nvjpeg_pool ? nvjpeg_pool->CpuFallbackDecoded() : 0;
  }
};
class WriterPool {
  std::deque<std::function<void()>> queue_;
  std::mutex mutex_;
  std::condition_variable can_push_, can_pop_;
  bool stop_ = false;
  std::exception_ptr error_;
  std::vector<std::thread> workers_;
  size_t max_queue_ = 8;

  void Run() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        can_pop_.wait(lock, [&] { return !queue_.empty() || stop_; });
        if (queue_.empty() && stop_)
          return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      can_push_.notify_one();
      const auto started = Clock::now();
      try {
        task();
        const double elapsed = Seconds(started);
        std::lock_guard<std::mutex> lock(mutex_);
        seconds += elapsed;
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_)
          error_ = std::current_exception();
        stop_ = true;
        can_push_.notify_all();
        can_pop_.notify_all();
        return;
      }
    }
  }

 public:
  double seconds = 0;

  explicit WriterPool(int threads = 4, size_t max_queue = 0) {
    const int n = std::clamp(threads, 1, 64);
    max_queue_ = max_queue ? max_queue : std::max<size_t>(8, size_t(n) * 2);
    workers_.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
      workers_.emplace_back([this] { Run(); });
  }

  ~WriterPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    can_push_.notify_all();
    can_pop_.notify_all();
    for (auto& w : workers_)
      if (w.joinable())
        w.join();
  }

  void Submit(std::function<void()> write) {
    std::unique_lock<std::mutex> lock(mutex_);
    can_push_.wait(lock, [&] { return queue_.size() < max_queue_ || error_ != nullptr || stop_; });
    if (error_)
      std::rethrow_exception(error_);
    queue_.push_back(std::move(write));
    can_pop_.notify_one();
  }

  void Finish() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    can_pop_.notify_all();
    for (auto& w : workers_)
      if (w.joinable())
        w.join();
    if (error_)
      std::rethrow_exception(error_);
  }
};
std::vector<size_t> Select(const std::vector<std::array<float, 3>>& points, const Rect& roi) {
  std::vector<size_t> order(points.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return points[a][2] > points[b][2]; });
  std::array<std::vector<size_t>, 64> cells;
  for (size_t i : order) {
    const int x = std::clamp(int((points[i][0] - roi.x) / roi.width * 8), 0, 7),
              y = std::clamp(int((points[i][1] - roi.y) / roi.height * 8), 0, 7);
    cells[y * 8 + x].push_back(i);
  }
  size_t occupied = 0;
  for (const auto& c : cells)
    if (!c.empty())
      ++occupied;
  if (!occupied)
    return {};
  const size_t quota = std::max<size_t>(1, 3072 / occupied);
  std::vector<uint8_t> use(points.size());
  for (const auto& cell : cells)
    for (size_t j = 0; j < std::min(quota, cell.size()); ++j)
      use[cell[j]] = 1;
  std::vector<size_t> result;
  for (size_t i : order)
    if (use[i] && result.size() < 3072)
      result.push_back(i);
  for (size_t i : order)
    if (!use[i] && result.size() < 3072)
      result.push_back(i);
  return result;
}
class FeatureCache {
  static constexpr size_t kCapacity = 3072;
  static constexpr size_t kKeypointsBytes = kCapacity * 2 * sizeof(float);
  static constexpr size_t kDescriptorsBytes = kCapacity * 256 * sizeof(float);
  static constexpr size_t kMaskBytes = kCapacity * sizeof(float);
  const fs::path work;
  std::list<uint32_t> order;
  struct Entry {
    size_t count = 0;
    Tensor keypoints, descriptors, mask;
    std::list<uint32_t>::iterator position;
  };
  std::map<uint32_t, Entry> entries;
  std::vector<std::shared_ptr<DeviceBuffer>> free_keypoints, free_descriptors, free_masks;
  HostBuffer pinned;
  ComputeStream upload_stream;
  struct Loaded {
    FeatureCompactFp16 value;
    double seconds;
  };
  std::map<uint32_t, std::future<Loaded>> pending;
  size_t max_entries = 64;

 public:
  explicit FeatureCache(fs::path path, size_t scene_images = 0)
      : work(std::move(path)), pinned(kKeypointsBytes + kDescriptorsBytes + kMaskBytes) {
    constexpr size_t kPerImageGpuBytes = kKeypointsBytes + kDescriptorsBytes + kMaskBytes;
    const uint64_t gpu_budget = ActiveHardwareProfile().GpuCacheBudgetBytes(2ULL << 30);
    max_entries = std::max<size_t>(64, size_t(gpu_budget / kPerImageGpuBytes));
    if (scene_images > 0)
      max_entries = std::min(max_entries, scene_images);
  }
  ~FeatureCache() {
    for (auto& job : pending)
      if (job.second.valid())
        job.second.wait();
    upload_stream.Synchronize();
  }
  double read_seconds = 0, wait_seconds = 0, upload_seconds = 0;
  void EnsureMinCapacity(size_t min_cap) { max_entries = std::max(max_entries, min_cap); }
  void Prefetch(uint32_t id) {
    if (entries.count(id) || pending.count(id) || pending.size() >= 8)
      return;
    const auto path = FeaturePath(work, id);
    pending.emplace(id, std::async(std::launch::async, [path] {
                      const auto started = Clock::now();
                      auto value = ReadFeaturesCompactFp16(path);
                      return Loaded{std::move(value), Seconds(started)};
                    }));
  }
  const Entry& Get(uint32_t id, StreamHandle consumer_stream = {}) {
    auto it = entries.find(id);
    if (it != entries.end()) {
      order.splice(order.begin(), order, it->second.position);
      return it->second;
    }
    if (entries.size() >= max_entries && !order.empty()) {
      if (consumer_stream)
        SynchronizeStream(consumer_stream);
      const auto evicted = entries.find(order.back());
      if (evicted != entries.end()) {
        auto recycle = [](std::shared_ptr<DeviceBuffer>& buf,
                          std::vector<std::shared_ptr<DeviceBuffer>>& pool) {
          if (buf && buf.use_count() == 1)
            pool.push_back(std::move(buf));
        };
        recycle(evicted->second.keypoints.device, free_keypoints);
        recycle(evicted->second.descriptors.device, free_descriptors);
        recycle(evicted->second.mask.device, free_masks);
        entries.erase(evicted);
      }
      order.pop_back();
    }
    Entry entry;
    FeatureCompactFp16 loaded_fs;
    const auto waiting = Clock::now();
    auto prefetched = pending.find(id);
    if (prefetched != pending.end()) {
      auto loaded = prefetched->second.get();
      read_seconds += loaded.seconds;
      loaded_fs = std::move(loaded.value);
      pending.erase(prefetched);
    } else {
      loaded_fs = ReadFeaturesCompactFp16(FeaturePath(work, id));
      read_seconds += Seconds(waiting);
    }
    wait_seconds += Seconds(waiting);
    const auto uploading = Clock::now();
    const auto n = loaded_fs.normalized.size();
    entry.count = n;
    auto acquire = [](std::vector<std::shared_ptr<DeviceBuffer>>& pool, size_t bytes) {
      if (!pool.empty()) {
        auto buf = std::move(pool.back());
        pool.pop_back();
        return buf;
      }
      return std::make_shared<DeviceBuffer>(bytes);
    };
    auto kp_dev = acquire(free_keypoints, kKeypointsBytes);
    auto desc_dev = acquire(free_descriptors, kDescriptorsBytes);
    auto mask_dev = acquire(free_masks, kMaskBytes);
    auto* kp_host = static_cast<float*>(pinned.data);
    auto* desc_host =
        reinterpret_cast<float*>(static_cast<uint8_t*>(pinned.data) + kKeypointsBytes);
    auto* mask_host = reinterpret_cast<float*>(static_cast<uint8_t*>(pinned.data) +
                                               kKeypointsBytes + kDescriptorsBytes);
    std::memcpy(kp_host, loaded_fs.normalized[0].data(), n * 2 * sizeof(float));
    if (n < kCapacity)
      std::memset(kp_host + n * 2, 0, (kCapacity - n) * 2 * sizeof(float));
    Float16ToFloat32(loaded_fs.descriptors_fp16.data(), desc_host, n * 256);
    if (n < kCapacity)
      std::memset(desc_host + n * 256, 0, (kCapacity - n) * 256 * sizeof(float));
    std::fill_n(mask_host, n, 1.f);
    if (n < kCapacity)
      std::fill_n(mask_host + n, kCapacity - n, 0.f);
    CopyH2DAsync(kp_dev->data, kp_host, kKeypointsBytes, upload_stream.Handle());
    CopyH2DAsync(desc_dev->data, desc_host, kDescriptorsBytes, upload_stream.Handle());
    CopyH2DAsync(mask_dev->data, mask_host, kMaskBytes, upload_stream.Handle());
    upload_stream.Synchronize();
    entry.keypoints.shape = {1, int64_t(kCapacity), 2};
    entry.keypoints.type = 0;
    entry.keypoints.device = std::move(kp_dev);
    entry.descriptors.shape = {1, int64_t(kCapacity), 256};
    entry.descriptors.type = 0;
    entry.descriptors.device = std::move(desc_dev);
    entry.mask.shape = {1, int64_t(kCapacity)};
    entry.mask.type = 0;
    entry.mask.device = std::move(mask_dev);
    upload_seconds += Seconds(uploading);
    order.push_front(id);
    entry.position = order.begin();
    auto [inserted, ok] = entries.emplace(id, std::move(entry));
    (void)ok;
    return inserted->second;
  }
};
class ArchiveWriterQueue {
  MatchArchiveWriter writer_;
  std::deque<MatchSet> queue_;
  std::mutex mutex_;
  std::condition_variable can_push_, can_pop_;
  bool stop_ = false;
  std::exception_ptr error_;
  std::thread worker_;

 public:
  double seconds = 0;
  explicit ArchiveWriterQueue(const fs::path& path)
      : writer_(path), worker_([this] { Run(); }) {}
  ~ArchiveWriterQueue() {
    if (worker_.joinable()) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
      }
      can_pop_.notify_all();
      worker_.join();
    }
  }
  void Submit(MatchSet&& item) {
    std::unique_lock<std::mutex> lock(mutex_);
    can_push_.wait(lock, [&] { return queue_.size() < 128 || error_ != nullptr; });
    if (error_)
      std::rethrow_exception(error_);
    queue_.push_back(std::move(item));
    can_pop_.notify_one();
  }
  void Finish() {
    if (!worker_.joinable())
      return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    can_pop_.notify_all();
    worker_.join();
    if (error_)
      std::rethrow_exception(error_);
  }

 private:
  void Run() {
    try {
      for (;;) {
        std::deque<MatchSet> batch;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          can_pop_.wait(lock, [&] { return !queue_.empty() || stop_; });
          if (queue_.empty() && stop_)
            break;
          batch.swap(queue_);
        }
        can_push_.notify_all();
        const auto started = Clock::now();
        for (const auto& m : batch)
          writer_.Append(m);
        seconds += Seconds(started);
      }
      const auto started = Clock::now();
      writer_.Flush();
      seconds += Seconds(started);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = std::current_exception();
      can_push_.notify_all();
    }
  }
};
// Spirula masks-small 9-class semantic segmentation of the centered fisheye square ROI.
// Internal cache/masks encoding: 0 = outside/person (default transient), 64 = movable candidate
// (vehicle/animal, judged in StaticMasks via positive motion proof), 96 = high-confidence mirror
// (excluded from SfM features), 128 = sky, 255 = static keep.
constexpr int kGroundingNumClasses = 9;
constexpr int kGroundingClassPerson = 0;
constexpr int kGroundingClassVehicle = 1;
constexpr int kGroundingClassAnimal = 2;
constexpr int kGroundingClassSky = 3;
constexpr int kGroundingClassMirror = 6;
constexpr int kGroundingClassValid = 8;
constexpr float kPersonCoreProb = 0.50f;
constexpr float kMovableProb = 0.50f;
constexpr float kMirrorProb = 0.70f;
constexpr float kSkyProb = 0.50f;
constexpr float kRimPersonSeedProb = 0.35f;
constexpr float kRimPersonWeakProb = 0.25f;
constexpr float kInteriorAttachProb = 0.25f;
constexpr int kInteriorAttachRadius = 10;
constexpr double kInteriorMaxPersonRatio = 1.0;
constexpr double kInteriorMaxDomainShare = 0.05;
constexpr int kAuxDownsample = 4;
constexpr int kRimBandCells = 9;
constexpr double kOperatorOuterBandRadiusFrac = 0.30;
constexpr double kMaxRimOperatorGrowShare = 0.20;
constexpr int kAccessoryCloseRadius = 14;
constexpr int kAccessoryBridgeDilateRadius = 4;
constexpr double kAccessoryMaxDomainShare = 0.08;
constexpr double kAccessoryMaxPersonRatio = 0.50;
constexpr double kPocketMaxDomainShare = 0.03;
constexpr double kPocketMinPeopleBorderShare = 0.35;
constexpr double kRimTemporalMaxDtS = 2.5;
constexpr int kRimTemporalReachCells = 11;
constexpr int kRimTemporalMarginAux = 2;
constexpr int kTransientMarginRadius = 4;

const Json& ExpectedGroundingClasses() {
  static const Json kClasses = {"person", "vehicle", "animal", "sky", "water",
                                "glass",  "mirror",  "screen", "valid"};
  return kClasses;
}

int GroundingSize(const Json& manifest) {
  if (!manifest.contains("grounding_classes") ||
      manifest.at("grounding_classes") != ExpectedGroundingClasses() ||
      !manifest.contains("models") || !manifest.at("models").contains("grounding") ||
      manifest.at("models").at("grounding").at("outputs") != Json{"probs"} ||
      !manifest.contains("grounding_size"))
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Invalid model package");
#else
    throw std::runtime_error(
        "Masks need 9-class grounding (outputs=[\"probs\"]); prepare the models with "
        "run.ps1 prepare-models");
#endif
  const int size = manifest.at("grounding_size").get<int>();
  if (size < 64)
    throw std::runtime_error("Invalid grounding model input size");
  return size;
}
// Square ROI centered on the principal point enclosing box within [0, width) x [0, height).
Rect CenterSquareRoi(const Camera& camera, const Rect& box, int target_side) {
  if (box.Empty())
    return {0, 0, camera.width, camera.height};
  const int rw = std::min(camera.width, target_side);
  const int rh = std::min(camera.height, target_side);
  int x0 = std::clamp(int(std::lround(camera.params[2] - 0.5 * rw)), 0, camera.width - rw);
  int y0 = std::clamp(int(std::lround(camera.params[3] - 0.5 * rh)), 0, camera.height - rh);
  const int x_lo = std::max(0, box.x + box.width - rw), x_hi = std::min(box.x, camera.width - rw);
  if (x_lo <= x_hi)
    x0 = std::clamp(x0, x_lo, x_hi);
  const int y_lo = std::max(0, box.y + box.height - rh), y_hi = std::min(box.y, camera.height - rh);
  if (y_lo <= y_hi)
    y0 = std::clamp(y0, y_lo, y_hi);
  return {x0, y0, rw, rh};
}
// Square ROI centered on the principal point that keeps full circular fisheye context while
// stripping 4:3 pillarbox borders so grounding runs at 1:1 aspect ratio without horizontal squashing.
Rect GroundingRoi(const Camera& camera, ImageView domain) {
  const Rect box = BoundingRect(domain);
  if (box.Empty())
    return {0, 0, camera.width, camera.height};
  const int need = std::max(box.width, box.height);
  const int side = std::min(std::max(std::min(camera.width, camera.height), need),
                            std::max(camera.width, camera.height));
  return CenterSquareRoi(camera, box, side);
}
// Tight 1:1 principal-point-centered square ROI over the active domain + 16 px context border,
// eliminating 38-45% dead fisheye vignette corners and 4:3 aspect squashing for DaD/DeDoDe/LoMa.
Rect FeatureRoi(const Camera& camera, ImageView domain) {
  const Rect box = BoundingRect(domain);
  if (box.Empty())
    return {0, 0, camera.width, camera.height};
  constexpr int kPad = 16;
  const int x0 = std::max(0, box.x - kPad), y0 = std::max(0, box.y - kPad);
  const int x1 = std::min(camera.width, box.x + box.width + kPad);
  const int y1 = std::min(camera.height, box.y + box.height + kPad);
  const Rect padded_box{x0, y0, x1 - x0, y1 - y0};
  const int need = std::max(padded_box.width, padded_box.height);
  const int side = std::min(need, std::max(camera.width, camera.height));
  return CenterSquareRoi(camera, padded_box, side);
}
void OrMaskInPlace(Image& dst, ImageView src) {
  for (size_t i = 0; i < dst.bytes.size(); ++i)
    dst.bytes[i] |= src.TypedData<uint8_t>()[i];
}
constexpr char kMaskGsmkMagic[8] = {'G', 'S', 'M', 'K', '\0', '\0', '\0', '\1'};
constexpr uint32_t kMaskGsmkMaxDim = 65536u;
constexpr uint64_t kMaskGsmkMaxPixels = 1ULL << 30;
constexpr size_t kMaskGsmkMaxRun = 0x00FFFFFFu;

struct LinearStep {
  int i0 = 0;
  int i1 = 0;
  float w0 = 1.0f;
  float w1 = 0.0f;
};

std::vector<LinearStep> BuildLinearTable(int src_n, int dst_n) {
  std::vector<LinearStep> out(static_cast<size_t>(dst_n));
  const double scale = double(src_n) / double(dst_n);
  for (int i = 0; i < dst_n; ++i) {
    const double fx = (i + 0.5) * scale - 0.5;
    const int s0 = int(std::floor(fx));
    const double a = fx - s0;
    const int i0 = std::clamp(s0, 0, src_n - 1);
    const int i1 = std::clamp(s0 + 1, 0, src_n - 1);
    if (i1 == i0 + 1) {
      out[size_t(i)] = {i0, i1, float(1.0 - a), float(a)};
    } else {
      out[size_t(i)] = {i0, i0, 1.0f, 0.0f};
    }
  }
  return out;
}

bool SpanHasNonZero(const uint8_t* data, int len) {
  uint64_t acc = 0;
  int x = 0;
  for (; x + 8 <= len; x += 8) {
    uint64_t w = 0;
    std::memcpy(&w, data + x, 8);
    acc |= w;
  }
  uint8_t tail = 0;
  for (; x < len; ++x)
    tail |= data[x];
  return (acc | uint64_t(tail)) != 0;
}

struct StreamingGsmkEncoder {
  std::vector<uint32_t> runs;
  bool has_pending = false;
  uint8_t pending_val = 0;
  size_t pending_len = 0;

  explicit StreamingGsmkEncoder(size_t reserve_runs = 4096) { runs.reserve(reserve_runs); }

  static size_t ScanRun(const uint8_t* data, size_t start, size_t limit, uint8_t val) {
    const uint64_t pat = uint64_t(val) * 0x0101010101010101ULL;
    size_t i = start + 1;
    while (i + 8 <= limit) {
      uint64_t word = 0;
      std::memcpy(&word, data + i, 8);
      if (word != pat)
        break;
      i += 8;
    }
    while (i < limit && data[i] == val)
      ++i;
    return i - start;
  }

  void AppendSpan(const uint8_t* data, size_t len) {
    size_t i = 0;
    while (i < len) {
      if (has_pending && data[i] == pending_val && pending_len < kMaskGsmkMaxRun) {
        const size_t limit = std::min(len, i + (kMaskGsmkMaxRun - pending_len));
        const size_t add = ScanRun(data, i, limit, pending_val);
        i += add;
        pending_len += add;
        if (pending_len == kMaskGsmkMaxRun) {
          runs.push_back((uint32_t(pending_len) << 8) | uint32_t(pending_val));
          has_pending = false;
          pending_len = 0;
        }
        continue;
      }
      if (has_pending) {
        runs.push_back((uint32_t(pending_len) << 8) | uint32_t(pending_val));
        has_pending = false;
        pending_len = 0;
      }
      const uint8_t val = data[i];
      const size_t limit = std::min(len, i + kMaskGsmkMaxRun);
      const size_t run = ScanRun(data, i, limit, val);
      i += run;
      if (run == kMaskGsmkMaxRun) {
        runs.push_back((uint32_t(run) << 8) | uint32_t(val));
      } else {
        has_pending = true;
        pending_val = val;
        pending_len = run;
      }
    }
  }

  void Finish(uint32_t w, uint32_t h, std::vector<uint8_t>& out_bytes) {
    if (has_pending) {
      runs.push_back((uint32_t(pending_len) << 8) | uint32_t(pending_val));
      has_pending = false;
      pending_len = 0;
    }
    out_bytes.resize(16 + runs.size() * sizeof(uint32_t));
    std::memcpy(out_bytes.data(), kMaskGsmkMagic, 8);
    std::memcpy(out_bytes.data() + 8, &w, 4);
    std::memcpy(out_bytes.data() + 12, &h, 4);
    if (!runs.empty())
      std::memcpy(out_bytes.data() + 16, runs.data(), runs.size() * sizeof(uint32_t));
  }
};

struct ChannelSampler {
  ImageView src;
  const std::vector<LinearStep>* tx = nullptr;
  const std::vector<LinearStep>* ty = nullptr;
  std::vector<uint8_t> row_nonzero;
  bool any_nonzero = false;
  std::array<int, 2> cached_sy{-1, -1};
  std::array<std::vector<float>, 2> cached_hrow;
  int next_slot = 0;

  void Init(ImageView view, const std::vector<LinearStep>* x_table,
            const std::vector<LinearStep>* y_table) {
    src = view;
    tx = x_table;
    ty = y_table;
    if (src.Empty())
      return;
    row_nonzero.assign(static_cast<size_t>(src.height), 0);
    for (int y = 0; y < src.height; ++y) {
      if (SpanHasNonZero(src.Row<uint8_t>(y), src.width)) {
        row_nonzero[size_t(y)] = 1;
        any_nonzero = true;
      }
    }
    if (any_nonzero) {
      const size_t dst_w = tx->size();
      cached_hrow[0].resize(dst_w);
      cached_hrow[1].resize(dst_w);
    }
  }

  bool HasActiveRow(int ry) const {
    if (!any_nonzero)
      return false;
    const LinearStep& sy = (*ty)[size_t(ry)];
    return row_nonzero[size_t(sy.i0)] != 0 ||
           (sy.i1 != sy.i0 && row_nonzero[size_t(sy.i1)] != 0);
  }

  const float* HorizontalRow(int sy) {
    if (cached_sy[0] == sy) {
      next_slot = 1;
      return cached_hrow[0].data();
    }
    if (cached_sy[1] == sy) {
      next_slot = 0;
      return cached_hrow[1].data();
    }
    const int slot = next_slot;
    next_slot ^= 1;
    cached_sy[size_t(slot)] = sy;
    float* out = cached_hrow[size_t(slot)].data();
    const uint8_t* srow = src.Row<uint8_t>(sy);
    const int dst_w = int(tx->size());
    const LinearStep* xp = tx->data();
    for (int x = 0; x < dst_w; ++x) {
      const LinearStep& s = xp[x];
      out[x] = s.w0 * float(srow[s.i0]) + s.w1 * float(srow[s.i1]);
    }
    return out;
  }

  void ApplyRow(int ry, const uint8_t* dom_row, uint8_t* out_row, uint8_t label) {
    if (!any_nonzero)
      return;
    const LinearStep& sy = (*ty)[size_t(ry)];
    const bool nz0 = row_nonzero[size_t(sy.i0)] != 0;
    const bool nz1 = (sy.i1 != sy.i0) && (row_nonzero[size_t(sy.i1)] != 0);
    if (!nz0 && !nz1)
      return;
    const float* h0 = nz0 ? HorizontalRow(sy.i0) : nullptr;
    const float* h1 = nz1 ? HorizontalRow(sy.i1) : nullptr;
    const int dst_w = int(tx->size());
    const float wy0 = sy.w0;
    const float wy1 = sy.w1;
    auto apply_rows = [&](auto&& sample_y) {
      for (int x = 0; x < dst_w; ++x) {
        if (dom_row[x] != 0 && std::clamp(int(sample_y(x) + 0.5f), 0, 255) >= 128)
          out_row[x] = label;
      }
    };
    if (h0 && h1)
      apply_rows([&](int x) { return wy0 * h0[x] + wy1 * h1[x]; });
    else if (h0)
      apply_rows([&](int x) { return wy0 * h0[x]; });
    else
      apply_rows([&](int x) { return wy1 * h1[x]; });
  }
};

void WriteBytes(const fs::path& path, const std::vector<uint8_t>& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream && !path.parent_path().empty()) {
    fs::create_directories(path.parent_path());
    stream.open(path, std::ios::binary | std::ios::trunc);
  }
  if (!stream)
    throw std::runtime_error("Cannot open mask file for writing: " + path.u8string());
  if (!bytes.empty())
    stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
  stream.close();
  if (!stream)
    throw std::runtime_error("Incomplete mask write: " + path.u8string());
}
}  // namespace

void ComposeFullMaskAndEncodeGsmk(ImageView transient_full, ImageView sky_full,
                                  ImageView movable_full, ImageView mirror_full,
                                  const Image& domain, const Rect& roi,
                                  std::vector<uint8_t>& out_gsmk, const fs::path& path) {
  if (domain.Empty() || domain.channels != 1 || domain.type != PixelType::U8 ||
      uint32_t(domain.width) > kMaskGsmkMaxDim || uint32_t(domain.height) > kMaskGsmkMaxDim ||
      uint64_t(domain.width) * uint64_t(domain.height) > kMaskGsmkMaxPixels) {
    throw std::runtime_error("Invalid domain for GSMK mask composition: " + path.u8string());
  }
  if (roi.Empty() || roi.x < 0 || roi.y < 0 || roi.x + roi.width > domain.width ||
      roi.y + roi.height > domain.height) {
    throw std::runtime_error("Invalid ROI for GSMK mask composition: " + path.u8string());
  }
  auto check_mask = [&](ImageView v, bool required) {
    if (v.Empty()) {
      if (required)
        throw std::runtime_error("Empty required mask input for GSMK composition: " +
                                 path.u8string());
      return;
    }
    if (v.channels != 1 || v.type != PixelType::U8)
      throw std::runtime_error("Mask input must be 1-channel U8: " + path.u8string());
  };
  check_mask(transient_full, true);
  check_mask(sky_full, true);
  check_mask(movable_full, false);
  check_mask(mirror_full, false);

  struct TablePair {
    int src_w = 0;
    int src_h = 0;
    std::vector<LinearStep> tx;
    std::vector<LinearStep> ty;
  };
  std::vector<TablePair> tables;
  tables.reserve(4);
  auto get_tables = [&](ImageView v) -> const TablePair& {
    for (const auto& t : tables) {
      if (t.src_w == v.width && t.src_h == v.height)
        return t;
    }
    tables.push_back({v.width, v.height, BuildLinearTable(v.width, roi.width),
                      BuildLinearTable(v.height, roi.height)});
    return tables.back();
  };

  ChannelSampler ch_transient, ch_sky, ch_movable, ch_mirror;
  {
    const auto& t = get_tables(transient_full);
    ch_transient.Init(transient_full, &t.tx, &t.ty);
  }
  {
    const auto& t = get_tables(sky_full);
    ch_sky.Init(sky_full, &t.tx, &t.ty);
  }
  if (!movable_full.Empty()) {
    const auto& t = get_tables(movable_full);
    ch_movable.Init(movable_full, &t.tx, &t.ty);
  }
  if (!mirror_full.Empty()) {
    const auto& t = get_tables(mirror_full);
    ch_mirror.Init(mirror_full, &t.tx, &t.ty);
  }

  const int w = domain.width;
  const int h = domain.height;
  const int roi_right = roi.x + roi.width;
  const int right_tail = w - roi_right;
  const int roi_bottom = roi.y + roi.height;
  std::vector<uint8_t> row_buf(static_cast<size_t>(roi.width));
  StreamingGsmkEncoder rle;

  for (int y = 0; y < h; ++y) {
    const uint8_t* dom_y = domain.Row<uint8_t>(y);
    if (y < roi.y || y >= roi_bottom) {
      rle.AppendSpan(dom_y, static_cast<size_t>(w));
      continue;
    }
    if (roi.x > 0)
      rle.AppendSpan(dom_y, static_cast<size_t>(roi.x));

    const int ry = y - roi.y;
    const uint8_t* dom_roi = dom_y + roi.x;
    const bool any_ch = ch_movable.HasActiveRow(ry) || ch_mirror.HasActiveRow(ry) ||
                        ch_sky.HasActiveRow(ry) || ch_transient.HasActiveRow(ry);
    if (any_ch && SpanHasNonZero(dom_roi, roi.width)) {
      std::memcpy(row_buf.data(), dom_roi, static_cast<size_t>(roi.width));
      ch_movable.ApplyRow(ry, dom_roi, row_buf.data(), 64);
      ch_mirror.ApplyRow(ry, dom_roi, row_buf.data(), 96);
      ch_sky.ApplyRow(ry, dom_roi, row_buf.data(), 128);
      ch_transient.ApplyRow(ry, dom_roi, row_buf.data(), 0);
      rle.AppendSpan(row_buf.data(), static_cast<size_t>(roi.width));
    } else {
      rle.AppendSpan(dom_roi, static_cast<size_t>(roi.width));
    }

    if (right_tail > 0)
      rle.AppendSpan(dom_y + roi_right, static_cast<size_t>(right_tail));
  }

  rle.Finish(uint32_t(w), uint32_t(h), out_gsmk);
}

Json CheckModels(const fs::path& root, const fs::path& image) {
  Image rgb = ReadImage(image, ImageReadMode::Color);
  SwapRedBlueInPlace(rgb);
  const auto manifest = ReadModelManifest(root);
  auto check = [](const Tensor& tensor, const std::vector<int64_t>& shape) {
    if (tensor.shape != shape)
      throw std::runtime_error("Model verification: unexpected output shape");
    const auto* values = tensor.Floats();
    for (size_t i = 0; i < tensor.Count(); ++i)
      if (!std::isfinite(values[i]))
        throw std::runtime_error("Model verification: nonfinite output");
  };
  Json report = {{"passed", true}, {"models", root.u8string()}, {"gpu", GpuInfo()}};
  std::vector<float> keypoints;
  Tensor descriptors;
  {
    Models models(root);
    const auto size = models.DetectorSize(rgb.width, rgb.height);
    report["detector_size"] = size;
    ImagePreprocessor pixels(models.Stream());
    pixels.Upload(rgb);
    const auto logits = models.Predict("detector", {pixels.Normalize(size[0], size[1])})[0];
    check(logits, {1, 1, size[1], size[0]});
    for (const auto& point : DetectKeypoints(logits, size[0], size[1], 3072, models.Stream())) {
      keypoints.push_back(point[0]);
      keypoints.push_back(point[1]);
    }
    report["inference"]["detector"] = models.Profile().at("detector");
  }
  const int64_t count = int64_t(keypoints.size() / 2);
  if (count < 32)
    throw std::runtime_error("Model verification image has fewer than 32 features");
  {
    Models models(root);
    ImagePreprocessor pixels(models.Stream());
    pixels.Upload(rgb);
    descriptors = models.Predict(
        "descriptor", {pixels.Normalize(784, 784),
                       Tensor::Float({1, count, 2}, keypoints.data(), keypoints.size())})[0];
    check(descriptors, {1, count, 256});
    if (std::all_of(descriptors.Floats(), descriptors.Floats() + descriptors.Count(),
                    [](float value) { return value == 0; }))
      throw std::runtime_error("Model verification: empty descriptors");
    report["inference"]["descriptor"] = models.Profile().at("descriptor");
  }
  {
    Models models(root);
    const auto k = Tensor::Upload({1, 3072, 2}, keypoints.data(), keypoints.size());
    const auto d = Tensor::Upload({1, 3072, 256}, descriptors.Floats(), descriptors.Count());
    const std::vector<float> valid(size_t(count), 1.f);
    const auto mask = Tensor::Upload({1, 3072}, valid.data(), valid.size());
    const auto matched = models.Predict("matcher", {k, k, d, d, mask, mask});
    if (matched.size() != 2 || matched[0].type != 2 ||
        matched[0].shape != std::vector<int64_t>{1, 3072})
      throw std::runtime_error("Model verification: invalid matcher output");
    check(matched[1], {1, 3072});
    size_t identities = 0;
    for (size_t i = 0; i < 3072; ++i) {
      const auto index = matched[0].Index(i);
      const float confidence = matched[1].Floats()[i];
      if (index < -1 || (index >= 0 && (i >= size_t(count) || index != int64_t(i))) ||
          confidence < 0 || confidence > 1.00001f)
        throw std::runtime_error("Model verification: invalid identity match");
      identities += index >= 0;
    }
    if (!identities)
      throw std::runtime_error("Model verification: no identity matches");
    if (models.MaxBatch("matcher") >= 2) {
      auto stack_buf = [&](const Tensor& src, size_t per_bytes, std::vector<int64_t> shape) {
        Tensor dst;
        dst.shape = std::move(shape);
        dst.type = src.type;
        dst.device = std::make_shared<DeviceBuffer>(2 * per_bytes);
        CopyD2DAsync(dst.device->data, src.device->data, per_bytes, models.Stream());
        CopyD2DAsync(static_cast<uint8_t*>(dst.device->data) + per_bytes, src.device->data,
                     per_bytes, models.Stream());
        return dst;
      };
      const auto bk = stack_buf(k, 3072 * 2 * sizeof(float), {2, 3072, 2});
      const auto bd = stack_buf(d, 3072 * 256 * sizeof(float), {2, 3072, 256});
      const auto bm = stack_buf(mask, 3072 * sizeof(float), {2, 3072});
      const auto bmatched = models.Predict("matcher", {bk, bk, bd, bd, bm, bm});
      if (bmatched.size() != 2 || bmatched[0].type != 2 ||
          bmatched[0].shape != std::vector<int64_t>{2, 3072})
        throw std::runtime_error("Model verification: invalid batched matcher output");
      check(bmatched[1], {2, 3072});
      for (int b = 0; b < 2; ++b)
        for (size_t i = 0; i < 3072; ++i)
          if (bmatched[0].Index(size_t(b) * 3072 + i) != matched[0].Index(i))
            throw std::runtime_error("Model verification: batched matcher index mismatch");
    }
    report["identity_matches"] = identities;
    report["matcher_max_batch"] = models.MaxBatch("matcher");
    report["inference"]["matcher"] = models.Profile().at("matcher");
  }
  // Single-pass wide-FOV monocular geometry (6 outputs), used by supervision export.
  {
    const Json expected_geo_outputs = {"normal", "logd", "sky", "see_through", "valid", "log_scale"};
    if (!manifest.contains("models") || !manifest.at("models").contains("geometry") ||
        manifest.at("models").at("geometry").at("outputs") != expected_geo_outputs ||
        !manifest.contains("geometry_size"))
      throw std::runtime_error("Model verification: geometry model does not match 6-output contract");
    Models models(root);
    ImagePreprocessor pixels(models.Stream());
    const int64_t size = manifest.at("geometry_size").get<int64_t>();
    if (size < 64)
      throw std::runtime_error("Model verification: invalid geometry_size");
    SquareInputTransform geo_t{};
    const Image prepared = PrepareSquareModelInput(rgb, int(size), geo_t);
    pixels.Upload(prepared);
    const auto outputs = models.Predict("geometry", {pixels.Normalize(int(size), int(size))});
    if (outputs.size() != 6)
      throw std::runtime_error("Model verification: invalid geometry output count");
    check(outputs[0], {1, size, size, 3});
    check(outputs[1], {1, size, size});
    check(outputs[2], {1, size, size});
    check(outputs[3], {1, size, size});
    check(outputs[4], {1, size, size});
    check(outputs[5], {1});
    const float* normals = outputs[0].Floats();
    const float* sky = outputs[2].Floats();
    const float* see_through = outputs[3].Floats();
    const float* valid = outputs[4].Floats();
    const float log_scale = outputs[5].Floats()[0];
    if (!std::isfinite(log_scale) || log_scale < -10.f || log_scale > 10.f)
      throw std::runtime_error("Model verification: geometry log_scale out of range");
    const size_t total_px = size_t(size) * size_t(size);
    for (size_t i = 0; i < total_px; ++i) {
      const float* n = normals + 3 * i;
      const float n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
      if (std::abs(n2 - 1.f) > 2e-3f)
        throw std::runtime_error("Model verification: nonunit geometry normal");
      if (sky[i] < -1e-3f || sky[i] > 1.001f || see_through[i] < -1e-3f ||
          see_through[i] > 1.001f || valid[i] < -1e-3f || valid[i] > 1.001f)
        throw std::runtime_error("Model verification: geometry probability out of [0, 1]");
    }
    size_t content_valid = 0;
    size_t content_sky = 0;
    size_t content_see_through = 0;
    const size_t content_px = size_t(geo_t.content_w) * size_t(geo_t.content_h);
    for (int y = 0; y < geo_t.content_h; ++y) {
      const size_t row = size_t(geo_t.pad_y + y) * size_t(size) + size_t(geo_t.pad_x);
      for (int x = 0; x < geo_t.content_w; ++x) {
        const size_t idx = row + size_t(x);
        content_valid += (valid[idx] >= 0.5f);
        content_sky += (sky[idx] >= 0.5f);
        content_see_through += (see_through[idx] >= 0.5f);
      }
    }
    if (content_valid * 2 < content_px)
      throw std::runtime_error("Model verification: geometry valid map is mostly invalid");
    report["geometry_size"] = size;
    report["geometry_valid_pixels"] = content_valid;
    report["geometry_sky_share"] = double(content_sky) / double(std::max<size_t>(1, content_px));
    report["geometry_see_through_share"] =
        double(content_see_through) / double(std::max<size_t>(1, content_px));
    report["geometry_log_scale"] = double(log_scale);
    report["inference"]["geometry"] = models.Profile().at("geometry");
  }
  // Single-pass 9-class semantic segmentation, used by masks.
  {
    const int64_t size = int64_t(GroundingSize(manifest));
    Models models(root);
    ImagePreprocessor pixels(models.Stream());
    SquareInputTransform grd_t{};
    const Image prepared = PrepareSquareModelInput(rgb, int(size), grd_t);
    pixels.Upload(prepared);
    const auto outputs = models.Predict("grounding", {pixels.Normalize(int(size), int(size))});
    if (outputs.size() != 1)
      throw std::runtime_error("Model verification: invalid grounding output count");
    check(outputs[0], {1, kGroundingNumClasses, size, size});
    const float* probs = outputs[0].Floats();
    const size_t plane = size_t(size) * size_t(size);
    const size_t content_px = size_t(grd_t.content_w) * size_t(grd_t.content_h);
    Json class_shares = Json::object();
    double valid_mean = 0.0;
    for (int c = 0; c < kGroundingNumClasses; ++c) {
      const float* ch = probs + size_t(c) * plane;
      for (size_t i = 0; i < plane; ++i) {
        if (ch[i] < -1e-3f || ch[i] > 1.001f)
          throw std::runtime_error("Model verification: grounding probability out of [0, 1]");
      }
      size_t active = 0;
      double sum = 0.0;
      for (int y = 0; y < grd_t.content_h; ++y) {
        const size_t row = size_t(grd_t.pad_y + y) * size_t(size) + size_t(grd_t.pad_x);
        for (int x = 0; x < grd_t.content_w; ++x) {
          const float p = ch[row + size_t(x)];
          sum += double(p);
          active += (p >= 0.5f);
        }
      }
      if (c == kGroundingClassValid)
        valid_mean = sum / double(std::max<size_t>(1, content_px));
      const std::string cname = manifest.at("grounding_classes").at(size_t(c)).get<std::string>();
      class_shares[cname] = double(active) / double(std::max<size_t>(1, content_px));
    }
    if (valid_mean < 0.5)
      throw std::runtime_error("Model verification: grounding valid channel mean below 0.5");
    report["grounding_size"] = size;
    report["grounding_class_shares"] = class_shares;
    report["inference"]["grounding"] = models.Profile().at("grounding");
  }
  return report;
}

size_t GrowRimPeopleFromProb(Image& people, Image& out_rim_person, Image& out_sem_weak,
                             const float* person_prob, ImageView roi_domain,
                             ImageView rim_zone, ImageView outer_band,
                             float seed_prob, float weak_prob, double max_grow_share) {
  const int w = people.width, h = people.height;
  const size_t cells = size_t(w) * size_t(h);
  if (w <= 0 || h <= 0 || roi_domain.width != w || roi_domain.height != h ||
      rim_zone.width != w || rim_zone.height != h || outer_band.width != w ||
      outer_band.height != h) {
    throw std::runtime_error("Invalid dimensions in GrowRimPeopleFromProb");
  }
  const uint8_t* dom_p = roi_domain.TypedData<uint8_t>();
  const uint8_t* rim_p = rim_zone.TypedData<uint8_t>();
  const uint8_t* band_p = outer_band.TypedData<uint8_t>();
  out_sem_weak = Image::Create(w, h, 1, PixelType::U8, true);
  size_t grown_pixels = 0;

  if (person_prob != nullptr) {
    for (size_t i = 0; i < cells; ++i) {
      if (band_p[i] != 0 && std::isfinite(person_prob[i]) && person_prob[i] >= weak_prob)
        out_sem_weak.bytes[i] = 255;
    }

    const ConnectedComponents ppl_cc = ConnectedComponentsWithStats(people, 8);
    std::vector<uint8_t> touches_rim(size_t(ppl_cc.count), 0);
    for (size_t i = 0; i < cells; ++i) {
      const int lbl = ppl_cc.labels[i];
      if (lbl > 0 && rim_p[i] != 0)
        touches_rim[size_t(lbl)] = 1;
    }

    std::vector<uint8_t> visited(cells, 0);
    std::vector<uint32_t> queue;
    std::vector<uint32_t> added;
    queue.reserve(1024);
    added.reserve(1024);

    const size_t dom_area = std::max<size_t>(1, CountNonZero(roi_domain));
    const size_t max_grow = size_t(std::lround(max_grow_share * double(dom_area)));
    for (size_t i = 0; i < cells; ++i) {
      const int lbl = ppl_cc.labels[i];
      const bool inst_seed = (lbl > 0 && touches_rim[size_t(lbl)] != 0);
      const bool sem_seed = (dom_p[i] != 0 && rim_p[i] != 0 && std::isfinite(person_prob[i]) &&
                             person_prob[i] >= seed_prob);
      if (inst_seed || sem_seed) {
        visited[i] = 1;
        queue.push_back(uint32_t(i));
        if (people.bytes[i] == 0) {
          added.push_back(uint32_t(i));
          if (added.size() > max_grow)
            break;
        }
      }
    }

    for (size_t head = 0; head < queue.size() && added.size() <= max_grow; ++head) {
      const uint32_t idx = queue[head];
      const int cx = int(idx % uint32_t(w));
      const int cy = int(idx / uint32_t(w));
      for (int dy = -1; dy <= 1; ++dy) {
        const int ny = cy + dy;
        if (ny < 0 || ny >= h)
          continue;
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0)
            continue;
          const int nx = cx + dx;
          if (nx < 0 || nx >= w)
            continue;
          const size_t nidx = size_t(ny) * size_t(w) + size_t(nx);
          if (visited[nidx])
            continue;
          const int nlbl = ppl_cc.labels[nidx];
          const bool traversable = (nlbl > 0 && touches_rim[size_t(nlbl)] != 0) ||
                                   (out_sem_weak.bytes[nidx] != 0);
          if (!traversable)
            continue;
          visited[nidx] = 1;
          queue.push_back(uint32_t(nidx));
          if (people.bytes[nidx] == 0) {
            added.push_back(uint32_t(nidx));
            if (added.size() > max_grow)
              break;
          }
        }
        if (added.size() > max_grow)
          break;
      }
      if (added.size() > max_grow)
        break;
    }

    if (!added.empty() && added.size() <= max_grow) {
      for (const uint32_t i : added)
        people.bytes[i] = 255;
      grown_pixels = added.size();
    }
  }

  out_rim_person = Image::Create(w, h, 1, PixelType::U8, true);
  if (CountNonZero(people) > 0) {
    const ConnectedComponents final_cc = ConnectedComponentsWithStats(people, 8);
    std::vector<uint8_t> touches_rim(size_t(final_cc.count), 0);
    for (size_t i = 0; i < cells; ++i) {
      const int lbl = final_cc.labels[i];
      if (lbl > 0 && rim_p[i] != 0)
        touches_rim[size_t(lbl)] = 1;
    }
    for (size_t i = 0; i < cells; ++i) {
      const int lbl = final_cc.labels[i];
      if (lbl > 0 && touches_rim[size_t(lbl)] != 0)
        out_rim_person.bytes[i] = 255;
    }
  }
  return grown_pixels;
}

GroundingMaskResult BuildGroundingMaskFromProbs(
    const float* probs_chw, int size, const SquareInputTransform& transform,
    ImageView roi_domain_full, ImageView roi_domain_aux,
    ImageView rim_zone_aux, ImageView outer_band_aux,
    GroundingMaskStats& stats) {
  if (!probs_chw || size <= 0 || transform.size != size ||
      transform.pad_x < 0 || transform.pad_y < 0 ||
      transform.content_w <= 0 || transform.content_h <= 0 ||
      transform.pad_x + transform.content_w > size ||
      transform.pad_y + transform.content_h > size) {
    throw std::runtime_error("Invalid transform or tensor in BuildGroundingMaskFromProbs");
  }
  const int cw = transform.content_w;
  const int ch = transform.content_h;
  const int aux_w = std::max(1, cw / kAuxDownsample);
  const int aux_h = std::max(1, ch / kAuxDownsample);
  if (roi_domain_full.width != cw || roi_domain_full.height != ch ||
      roi_domain_full.type != PixelType::U8 || roi_domain_full.channels != 1 ||
      roi_domain_aux.width != aux_w || roi_domain_aux.height != aux_h ||
      rim_zone_aux.width != aux_w || rim_zone_aux.height != aux_h ||
      outer_band_aux.width != aux_w || outer_band_aux.height != aux_h) {
    throw std::runtime_error("Grounding domain grid dimensions mismatch");
  }

  const size_t plane = size_t(size) * size_t(size);
  const float* person_plane = probs_chw + size_t(kGroundingClassPerson) * plane;
  const float* vehicle_plane = probs_chw + size_t(kGroundingClassVehicle) * plane;
  const float* animal_plane = probs_chw + size_t(kGroundingClassAnimal) * plane;
  const float* sky_plane = probs_chw + size_t(kGroundingClassSky) * plane;
  const float* mirror_plane = probs_chw + size_t(kGroundingClassMirror) * plane;

  // 1) Full-resolution content rect extraction: sharp sky, movable (vehicle|animal), high-conf
  //    mirror, and person core >= 0.50, plus max-pooled person probability onto aux_w x aux_h.
  Image person_core_full = Image::Create(cw, ch, 1, PixelType::U8, true);
  Image sky_full = Image::Create(cw, ch, 1, PixelType::U8, true);
  Image movable_full = Image::Create(cw, ch, 1, PixelType::U8, true);
  Image mirror_full = Image::Create(cw, ch, 1, PixelType::U8, true);
  std::vector<float> person_prob_aux(size_t(aux_w) * size_t(aux_h), 0.f);
  std::vector<int> x_to_aux(static_cast<size_t>(cw));
  for (int x = 0; x < cw; ++x)
    x_to_aux[size_t(x)] = std::min(aux_w - 1, (x * aux_w) / cw);

  size_t sky_pixels = 0;
  size_t movable_pixels = 0;
  size_t mirror_pixels = 0;
  size_t core_full_pixels = 0;
  for (int y = 0; y < ch; ++y) {
    const int ay = std::min(aux_h - 1, (y * aux_h) / ch);
    const uint8_t* dom_row = roi_domain_full.Row<uint8_t>(y);
    uint8_t* core_row = person_core_full.Row<uint8_t>(y);
    uint8_t* sky_row = sky_full.Row<uint8_t>(y);
    uint8_t* mov_row = movable_full.Row<uint8_t>(y);
    uint8_t* mir_row = mirror_full.Row<uint8_t>(y);
    float* aux_row = person_prob_aux.data() + size_t(ay) * size_t(aux_w);
    const size_t src_row = size_t(transform.pad_y + y) * size_t(size) + size_t(transform.pad_x);
    for (int x = 0; x < cw; ++x) {
      if (dom_row[x] == 0)
        continue;
      const size_t src_idx = src_row + size_t(x);
      const float ps = sky_plane[src_idx];
      if (std::isfinite(ps) && ps >= kSkyProb) {
        sky_row[x] = 255;
        ++sky_pixels;
      }
      const float pv = vehicle_plane[src_idx];
      const float pa = animal_plane[src_idx];
      if ((std::isfinite(pv) && pv >= kMovableProb) ||
          (std::isfinite(pa) && pa >= kMovableProb)) {
        mov_row[x] = 255;
        ++movable_pixels;
      }
      const float pm = mirror_plane[src_idx];
      if (std::isfinite(pm) && pm >= kMirrorProb) {
        mir_row[x] = 255;
        ++mirror_pixels;
      }
      const float pp = person_plane[src_idx];
      if (std::isfinite(pp)) {
        if (pp >= kPersonCoreProb) {
          core_row[x] = 255;
          ++core_full_pixels;
        }
        float& slot = aux_row[x_to_aux[size_t(x)]];
        if (pp > slot)
          slot = pp;
      }
    }
  }
  if (sky_pixels > 0)
    ++stats.sky_images;
  if (movable_pixels > 0)
    ++stats.movable_images;
  if (mirror_pixels > 0)
    ++stats.mirror_images;

  // 2) Aux-grid post-processing: initialize core >= 0.50, rim growth, core-attached interior BFS,
  //    compact accessory bridge, and small pocket fill.
  const size_t aux_cells = size_t(aux_w) * size_t(aux_h);
  const uint8_t* dom_aux_p = roi_domain_aux.TypedData<uint8_t>();
  const int dom_area = std::max(1, int(CountNonZero(roi_domain_aux)));

  Image people_aux = Image::Create(aux_w, aux_h, 1, PixelType::U8, true);
  Image core_aux = Image::Create(aux_w, aux_h, 1, PixelType::U8, true);
  size_t core_aux_area = 0;
  for (size_t i = 0; i < aux_cells; ++i) {
    if (dom_aux_p[i] != 0 && person_prob_aux[i] >= kPersonCoreProb) {
      people_aux.bytes[i] = 255;
      core_aux.bytes[i] = 255;
      ++core_aux_area;
    }
  }

  Image rim_person, sem_weak;
  stats.rim_grown_pixels += GrowRimPeopleFromProb(
      people_aux, rim_person, sem_weak, person_prob_aux.data(), roi_domain_aux,
      rim_zone_aux, outer_band_aux, kRimPersonSeedProb, kRimPersonWeakProb,
      kMaxRimOperatorGrowShare);

  const int aux_long = std::max(aux_w, aux_h);
  const int r_attach = std::clamp(
      int(std::lround(double(kInteriorAttachRadius) * double(aux_long) / 252.0)),
      2, kInteriorAttachRadius);
  const int r_close = std::clamp(
      int(std::lround(double(kAccessoryCloseRadius) * double(aux_long) / 252.0)),
      1, kAccessoryCloseRadius);
  const int r_bridge = std::clamp(
      int(std::lround(double(kAccessoryBridgeDilateRadius) * double(aux_long) / 252.0)),
      1, kAccessoryBridgeDilateRadius);

  // Core-attached interior hysteresis BFS: attaches faint limbs (>= 0.25) strictly connected to
  // confident >= 0.50 cores within r_attach, without ever seeding isolated static robot blobs.
  if (core_aux_area > 0) {
    const int ak = 2 * r_attach + 1;
    const Image reach = Dilate(core_aux, ak, ak, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    const size_t max_interior = std::min(
        size_t(std::lround(kInteriorMaxPersonRatio * double(core_aux_area))),
        size_t(std::lround(kInteriorMaxDomainShare * double(dom_area))));
    if (max_interior > 0) {
      std::vector<uint8_t> visited(aux_cells, 0);
      std::vector<uint32_t> queue;
      std::vector<uint32_t> added;
      queue.reserve(core_aux_area + 128);
      added.reserve(std::min<size_t>(max_interior, 512));
      for (size_t i = 0; i < aux_cells; ++i) {
        if (core_aux.bytes[i] != 0) {
          visited[i] = 1;
          queue.push_back(uint32_t(i));
        }
      }
      for (size_t head = 0; head < queue.size(); ++head) {
        const uint32_t idx = queue[head];
        const int cx = int(idx % uint32_t(aux_w));
        const int cy = int(idx / uint32_t(aux_w));
        for (int dy = -1; dy <= 1; ++dy) {
          const int ny = cy + dy;
          if (ny < 0 || ny >= aux_h)
            continue;
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0)
              continue;
            const int nx = cx + dx;
            if (nx < 0 || nx >= aux_w)
              continue;
            const size_t nidx = size_t(ny) * size_t(aux_w) + size_t(nx);
            if (visited[nidx] || dom_aux_p[nidx] == 0 || reach.bytes[nidx] == 0)
              continue;
            if (person_prob_aux[nidx] < kInteriorAttachProb)
              continue;
            visited[nidx] = 1;
            queue.push_back(uint32_t(nidx));
            if (people_aux.bytes[nidx] == 0) {
              added.push_back(uint32_t(nidx));
              if (added.size() > max_interior)
                break;
            }
          }
          if (added.size() > max_interior)
            break;
        }
        if (added.size() > max_interior)
          break;
      }
      if (!added.empty() && added.size() <= max_interior) {
        for (const uint32_t i : added)
          people_aux.bytes[i] = 255;
        stats.interior_grown_pixels += added.size();
      }
    }
  }

  const int people_area = int(CountNonZero(people_aux));
  if (people_area > 0) {
    const int close_k = 2 * r_close + 1;
    const Image closed = MorphClose(people_aux, close_k, close_k, MorphShape::Ellipse);
    Image bridge = Image::Create(aux_w, aux_h, 1, PixelType::U8, false);
    for (size_t i = 0; i < aux_cells; ++i)
      bridge.bytes[i] = (closed.bytes[i] && !people_aux.bytes[i]) ? 255 : 0;
    if (CountNonZero(bridge) > 0) {
      const ConnectedComponents cc = ConnectedComponentsWithStats(bridge, 8);
      const int max_bridge_area =
          std::min(int(std::lround(kAccessoryMaxDomainShare * dom_area)),
                   int(std::lround(kAccessoryMaxPersonRatio * people_area)));
      Image compact_bridge = Image::Create(aux_w, aux_h, 1, PixelType::U8, true);
      std::vector<uint8_t> keep_lbl(size_t(cc.count), 0);
      for (int label = 1; label < cc.count; ++label) {
        if (cc.stats[size_t(label)].area <= max_bridge_area) {
          keep_lbl[size_t(label)] = 1;
          ++stats.accessory_bridges;
        }
      }
      for (size_t i = 0; i < aux_cells; ++i)
        if (cc.labels[i] > 0 && keep_lbl[size_t(cc.labels[i])])
          compact_bridge.bytes[i] = 255;
      if (CountNonZero(compact_bridge) > 0) {
        const int bd_k = 2 * r_bridge + 1;
        const Image expanded = Dilate(compact_bridge, bd_k, bd_k, MorphShape::Ellipse);
        OrMaskInPlace(people_aux, expanded);
      }
    }

    Image free_zone = Image::Create(aux_w, aux_h, 1, PixelType::U8, false);
    for (size_t i = 0; i < aux_cells; ++i)
      free_zone.bytes[i] = (people_aux.bytes[i] == 0 && dom_aux_p[i] > 0) ? 255 : 0;
    const ConnectedComponents free_cc = ConnectedComponentsWithStats(free_zone, 8);
    const int max_pocket_area = int(std::lround(kPocketMaxDomainShare * dom_area));
    for (int label = 1; label < free_cc.count; ++label) {
      if (free_cc.stats[size_t(label)].area > max_pocket_area)
        continue;
      Image comp = Image::Create(aux_w, aux_h, 1, PixelType::U8, false);
      for (size_t i = 0; i < aux_cells; ++i)
        comp.bytes[i] = free_cc.labels[i] == label ? 255 : 0;
      const Image dilated = Dilate(comp, 3, 3, MorphShape::Rect);
      int border_total = 0, border_people = 0;
      for (size_t i = 0; i < aux_cells; ++i) {
        if (dilated.bytes[i] && !comp.bytes[i]) {
          ++border_total;
          border_people += people_aux.bytes[i] != 0;
        }
      }
      if (border_total > 0 &&
          double(border_people) >= kPocketMinPeopleBorderShare * double(border_total)) {
        OrMaskInPlace(people_aux, comp);
        ++stats.filled_pockets;
      }
    }
  }
  if (core_full_pixels > 0 || people_area > 0)
    ++stats.person_frames;

  return {std::move(person_core_full), std::move(sky_full), std::move(movable_full),
          std::move(mirror_full),      std::move(people_aux), std::move(rim_person),
          std::move(sem_weak)};
}

Image FinalizeTransientFull(ImageView person_core_full, ImageView people_aux, int margin_radius) {
  if (person_core_full.Empty() || person_core_full.type != PixelType::U8 ||
      person_core_full.channels != 1 || people_aux.Empty() ||
      people_aux.type != PixelType::U8 || people_aux.channels != 1) {
    throw std::runtime_error("Invalid arguments in FinalizeTransientFull");
  }
  const int w = person_core_full.width, h = person_core_full.height;
  const Image aux_up = Resize(people_aux, w, h, ResizeMode::Linear);
  Image combined = Image::Create(w, h, 1, PixelType::U8, false);
  const uint8_t* core_p = person_core_full.TypedData<uint8_t>();
  const size_t n = combined.Pixels();
  bool any = false;
  for (size_t i = 0; i < n; ++i) {
    const uint8_t v = (core_p[i] != 0 || aux_up.bytes[i] >= 128) ? 255 : 0;
    combined.bytes[i] = v;
    any = any || (v != 0);
  }
  if (any && margin_radius > 0) {
    const int k = 2 * margin_radius + 1;
    combined = Dilate(combined, k, k, MorphShape::Ellipse, BorderMode::Constant, 0.0);
  }
  return combined;
}

bool ApplyRimTemporalFill(Image& transient, const Image& rim_curr, const Image& sem_weak,
                          const Image* rim_prev, double dt_prev_s,
                          const Image* rim_next, double dt_next_s,
                          ImageView outer_band, int margin_radius) {
  const int w = transient.width, h = transient.height;
  const size_t cells = size_t(w) * size_t(h);
  const bool has_prev = (rim_prev != nullptr && dt_prev_s >= 0.0 && dt_prev_s <= kRimTemporalMaxDtS);
  const bool has_next = (rim_next != nullptr && dt_next_s >= 0.0 && dt_next_s <= kRimTemporalMaxDtS);
  if (!has_prev && !has_next)
    return false;

  const uint8_t* band_p = outer_band.TypedData<uint8_t>();
  Image added = Image::Create(w, h, 1, PixelType::U8, true);
  bool any_added = false;

  if (has_prev && has_next) {
    for (size_t i = 0; i < cells; ++i) {
      if (band_p[i] != 0 && rim_prev->bytes[i] != 0 && rim_next->bytes[i] != 0 &&
          transient.bytes[i] == 0) {
        added.bytes[i] = 255;
        any_added = true;
      }
    }
  }

  if (CountNonZero(sem_weak) > 0 && CountNonZero(rim_curr) > 0) {
    const int rk = 2 * kRimTemporalReachCells + 1;
    const Image reach_seed = Dilate(rim_curr, rk, rk, MorphShape::Ellipse);
    for (size_t i = 0; i < cells; ++i) {
      if (band_p[i] == 0 || sem_weak.bytes[i] == 0 || reach_seed.bytes[i] == 0 ||
          transient.bytes[i] != 0)
        continue;
      const bool adj_hit =
          (has_prev && rim_prev->bytes[i] != 0) || (has_next && rim_next->bytes[i] != 0);
      if (adj_hit) {
        added.bytes[i] = 255;
        any_added = true;
      }
    }
  }

  if (!any_added)
    return false;
  const int mk = 2 * std::max(0, margin_radius) + 1;
  const Image grown = (mk > 1) ? Dilate(added, mk, mk, MorphShape::Ellipse) : added;
  OrMaskInPlace(transient, grown.View());
  return true;
}

Json MakeMasks(const Scene& scene, const fs::path& work, const fs::path& root, int workers) {
  const auto started = Clock::now();
  FrontendTiming timing;
  std::vector<uint8_t> need_write(scene.images.size(), 0);
  size_t missing_count = 0;
  for (size_t i = 0; i < scene.images.size(); ++i) {
    const auto& record = scene.images[i];
    const auto path = MaskPath(work, record.id);
    const auto& camera = scene.cameras[record.camera];
    if (fs::exists(path)) {
      const auto h = ImageHeader(path);
      if (h.at("width") != camera.width || h.at("height") != camera.height || h.at("mode") != "L")
        throw std::runtime_error("Invalid mask cache");
      ++timing.reused;
    } else {
      need_write[i] = 1;
      ++missing_count;
    }
  }
  if (missing_count == 0)
    return timing.Report(started);

  // When resuming after a partial run, include immediate same-camera chronological neighbors within
  // kRimTemporalMaxDtS as read-only context frames so ApplyRimTemporalFill matches a full run.
  std::vector<uint8_t> include_frame = need_write;
  if (timing.reused > 0) {
    std::array<std::vector<size_t>, 2> cam_order;
    for (size_t i = 0; i < scene.images.size(); ++i)
      cam_order[scene.images[i].camera].push_back(i);
    for (int c = 0; c < 2; ++c) {
      const auto& ord = cam_order[size_t(c)];
      for (size_t pos = 0; pos < ord.size(); ++pos) {
        const size_t idx = ord[pos];
        if (!need_write[idx])
          continue;
        if (pos > 0) {
          const size_t prev_idx = ord[pos - 1];
          if (!include_frame[prev_idx] &&
              ExposureDeltaSeconds(scene.images[idx], scene.images[prev_idx]) <= kRimTemporalMaxDtS)
            include_frame[prev_idx] = 1;
        }
        if (pos + 1 < ord.size()) {
          const size_t next_idx = ord[pos + 1];
          if (!include_frame[next_idx] &&
              ExposureDeltaSeconds(scene.images[next_idx], scene.images[idx]) <= kRimTemporalMaxDtS)
            include_frame[next_idx] = 1;
        }
      }
    }
  }
  std::vector<Exposure> pending;
  std::vector<uint8_t> pending_write;
  pending.reserve(missing_count + 8);
  pending_write.reserve(missing_count + 8);
  for (size_t i = 0; i < scene.images.size(); ++i) {
    if (include_frame[i]) {
      pending.push_back(scene.images[i]);
      pending_write.push_back(need_write[i]);
    }
  }
  Models models(root);
  ImagePreprocessor pixels(models.Stream());
  // Semantic grounding predicts person and sky probabilities; the rest of the domain stays static.
  const int grounding_size = GroundingSize(models.Manifest());
  const std::array<Image, 2> domains{scene.cameras[0].Mask(), scene.cameras[1].Mask()};
  const std::array<Rect, 2> rois{GroundingRoi(scene.cameras[0], domains[0]),
                                 GroundingRoi(scene.cameras[1], domains[1])};
  const int rim_k = 2 * kRimBandCells + 1;
  std::array<Image, 2> roi_domains_full, roi_domains_aux, rim_zones_aux, outer_bands_aux;
  for (int c = 0; c < 2; ++c) {
    const Image cropped = Crop(domains[c], rois[c]);
    const SquareInputTransform ct =
        PlanSquareInputTransform(rois[c].width, rois[c].height, grounding_size);
    const int cw = ct.content_w, ch = ct.content_h;
    const Image full_res = Resize(cropped, cw, ch, ResizeMode::Area);
    Image dom_full = Image::Create(cw, ch, 1, PixelType::U8, false);
    for (size_t i = 0; i < dom_full.Pixels(); ++i)
      dom_full.bytes[i] = full_res.bytes[i] >= 128 ? 255 : 0;

    const int aux_w = std::max(1, cw / kAuxDownsample);
    const int aux_h = std::max(1, ch / kAuxDownsample);
    const Image aux_res = Resize(cropped, aux_w, aux_h, ResizeMode::Area);
    Image dom_aux = Image::Create(aux_w, aux_h, 1, PixelType::U8, false);
    const size_t aux_n = dom_aux.Pixels();
    for (size_t i = 0; i < aux_n; ++i)
      dom_aux.bytes[i] = aux_res.bytes[i] >= 128 ? 255 : 0;

    const int outer_cells = std::max(
        kRimBandCells + 2,
        int(std::lround(kOperatorOuterBandRadiusFrac * 0.5 * std::min(aux_w, aux_h))));
    const int outer_k = 2 * outer_cells + 1;
    const Image inner = Erode(dom_aux, rim_k, rim_k, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    Image rim = Image::Create(aux_w, aux_h, 1, PixelType::U8, false);
    for (size_t i = 0; i < aux_n; ++i)
      rim.bytes[i] = (dom_aux.bytes[i] == 0 || inner.bytes[i] == 0) ? 255 : 0;
    const Image core =
        Erode(dom_aux, outer_k, outer_k, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    Image band = Image::Create(aux_w, aux_h, 1, PixelType::U8, false);
    for (size_t i = 0; i < aux_n; ++i)
      band.bytes[i] = (dom_aux.bytes[i] != 0 && core.bytes[i] == 0) ? 255 : 0;

    roi_domains_full[c] = std::move(dom_full);
    roi_domains_aux[c] = std::move(dom_aux);
    rim_zones_aux[c] = std::move(rim);
    outer_bands_aux[c] = std::move(band);
  }
  GroundingMaskStats stats{};
  double temp_fill_seconds = 0;
  ImageReader reader(pending, work, grounding_size, rois,
                     {Point2i{scene.cameras[0].width, scene.cameras[0].height},
                      Point2i{scene.cameras[1].width, scene.cameras[1].height}});
  const int eff_workers = workers > 0 ? workers : ActiveHardwareProfile().AutoWorkers();
  const int mask_writers = std::clamp(eff_workers, 2, 32);
  const int post_threads = std::clamp(eff_workers / 2, 2, 16);
  const size_t max_post_in_flight = std::max<size_t>(6, size_t(post_threads) * 2);
  WriterPool post_pool(post_threads, max_post_in_flight);
  WriterPool writer(mask_writers, std::max<size_t>(16, size_t(mask_writers) * 2));

  struct PostTaskResult {
    Exposure record;
    GroundingMaskResult res;
    GroundingMaskStats delta;
    bool write_output = true;
  };
  struct BufferedMaskFrame {
    Exposure record;
    GroundingMaskResult res;
    bool write_output = true;
  };
  auto accum_stats = [&](const GroundingMaskStats& d) {
    stats.person_frames += d.person_frames;
    stats.rim_grown_pixels += d.rim_grown_pixels;
    stats.interior_grown_pixels += d.interior_grown_pixels;
    stats.rim_temporal_filled_frames += d.rim_temporal_filled_frames;
    stats.accessory_bridges += d.accessory_bridges;
    stats.filled_pockets += d.filled_pockets;
    stats.sky_images += d.sky_images;
    stats.movable_images += d.movable_images;
    stats.mirror_images += d.mirror_images;
  };

  std::array<std::deque<std::future<PostTaskResult>>, 2> pending_post;
  std::deque<uint32_t> submit_order;
  std::array<std::deque<BufferedMaskFrame>, 2> queues;
  std::array<Image, 2> prev_rim;
  std::array<Exposure, 2> prev_record{};
  std::array<bool, 2> has_prev{false, false};

  auto flush_head = [&](uint32_t cam_id) {
    auto& q = queues[cam_id];
    BufferedMaskFrame curr = std::move(q.front());
    q.pop_front();
    const BufferedMaskFrame* next = q.empty() ? nullptr : &q.front();
    const auto fill_started = Clock::now();
    const double dt_prev =
        has_prev[cam_id] ? ExposureDeltaSeconds(curr.record, prev_record[cam_id]) : -1.0;
    const double dt_next =
        next ? ExposureDeltaSeconds(next->record, curr.record) : -1.0;
    Image next_prev_rim = std::move(curr.res.rim_person);
    if (curr.write_output) {
      const bool had_people =
          CountNonZero(curr.res.people_aux) > 0 || CountNonZero(curr.res.person_core_full) > 0;
      if (ApplyRimTemporalFill(curr.res.people_aux, next_prev_rim, curr.res.sem_weak,
                               has_prev[cam_id] ? &prev_rim[cam_id] : nullptr, dt_prev,
                               next ? &next->res.rim_person : nullptr, dt_next,
                               outer_bands_aux[cam_id].View(), kRimTemporalMarginAux)) {
        ++stats.rim_temporal_filled_frames;
        if (!had_people)
          ++stats.person_frames;
      }
      temp_fill_seconds += Seconds(fill_started);
    }
    curr.res.sem_weak = {};
    curr.res.rim_person = {};
    prev_rim[cam_id] = std::move(next_prev_rim);
    prev_record[cam_id] = curr.record;
    has_prev[cam_id] = true;

    if (!curr.write_output)
      return;
    const auto path = MaskPath(work, curr.record.id);
    const Image* domain = &domains[cam_id];
    const Rect roi = rois[cam_id];
    writer.Submit([path, person_core_full = std::move(curr.res.person_core_full),
                   people_aux = std::move(curr.res.people_aux),
                   sky_full = std::move(curr.res.sky_full),
                   movable_full = std::move(curr.res.movable_full),
                   mirror_full = std::move(curr.res.mirror_full), domain, roi] {
      const Image transient_full =
          FinalizeTransientFull(person_core_full.View(), people_aux.View(), kTransientMarginRadius);
      std::vector<uint8_t> out_gsmk;
      ComposeFullMaskAndEncodeGsmk(transient_full.View(), sky_full.View(),
                                   movable_full.View(), mirror_full.View(), *domain, roi,
                                   out_gsmk, path);
      const auto temporary = path.parent_path() / (path.stem().u8string() + ".writing.gsmk");
      WriteBytes(temporary, out_gsmk);
      PublishFile(temporary, path);
    });
  };

  auto materialize_one = [&]() {
    const uint32_t cid = submit_order.front();
    submit_order.pop_front();
    auto& pq = pending_post[cid];
    auto task = pq.front().get();
    pq.pop_front();
    if (task.write_output)
      accum_stats(task.delta);
    queues[cid].push_back({task.record, std::move(task.res), task.write_output});
    if (queues[cid].size() >= 2)
      flush_head(cid);
  };

  auto drain_ready_post = [&]() {
    while (!submit_order.empty()) {
      const uint32_t cid = submit_order.front();
      auto& front_fut = pending_post[cid].front();
      if (submit_order.size() < max_post_in_flight &&
          front_fut.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        break;
      }
      materialize_one();
    }
  };

  for (size_t pi = 0; pi < pending.size(); ++pi) {
    const auto& record = pending[pi];
    const bool write_output = pending_write[pi] != 0;
    auto phase = Clock::now();
    auto image = reader.Next();
    timing.wait += Seconds(phase);
    timing.decode += image.decode;
    timing.preprocess += image.preprocess;
    phase = Clock::now();
    if (image.d_grounding)
      pixels.AttachDeviceRgb(static_cast<const uint8_t*>(image.d_grounding->data), grounding_size,
                             grounding_size);
    else
      pixels.Upload(image.grounding);
    auto outputs =
        models.Predict("grounding", {pixels.Normalize(grounding_size, grounding_size)});
    if (image.d_grounding) {
      SynchronizeStream(models.Stream());
      reader.RecycleDevice(std::move(image.d_grounding));
    }
    timing.gpu_pipeline += Seconds(phase);
    if (outputs.size() != 1 ||
        outputs[0].shape !=
            std::vector<int64_t>{1, kGroundingNumClasses, grounding_size, grounding_size})
      throw std::runtime_error("Unexpected grounding output shape");

    const uint32_t cam_id = record.camera;
    const ImageView dom_full_view = roi_domains_full[cam_id].View();
    const ImageView dom_aux_view = roi_domains_aux[cam_id].View();
    const ImageView rim_view = rim_zones_aux[cam_id].View();
    const ImageView band_view = outer_bands_aux[cam_id].View();
    const SquareInputTransform transform = image.grounding_transform;
    auto ptask = std::make_shared<std::packaged_task<PostTaskResult()>>(
        [record, outputs = std::move(outputs), grounding_size, transform, dom_full_view,
         dom_aux_view, rim_view, band_view, write_output]() mutable {
          GroundingMaskStats delta{};
          GroundingMaskResult res = BuildGroundingMaskFromProbs(
              outputs[0].Floats(), grounding_size, transform, dom_full_view, dom_aux_view,
              rim_view, band_view, delta);
          return PostTaskResult{record, std::move(res), delta, write_output};
        });
    pending_post[cam_id].push_back(ptask->get_future());
    submit_order.push_back(cam_id);
    post_pool.Submit([ptask]() { (*ptask)(); });
    drain_ready_post();
    if (write_output) {
      ++timing.computed;
      if (record.id % 16 == 0)
        Log("Masks " + std::to_string(record.id + 1) + "/" + std::to_string(scene.images.size()));
    }
  }
  while (!submit_order.empty())
    materialize_one();
  post_pool.Finish();
  for (uint32_t c = 0; c < 2; ++c) {
    while (!queues[c].empty())
      flush_head(c);
  }
  writer.Finish();
  timing.nvjpeg_decoded = reader.GpuDecoded();
  timing.cpu_fallback_decoded = reader.CpuFallbackDecoded();
  timing.postprocess = post_pool.seconds + temp_fill_seconds;
  timing.write = writer.seconds;
  auto report = timing.Report(started, &models);
  Json roi_json = Json::array();
  for (const auto& roi : rois)
    roi_json.push_back({roi.x, roi.y, roi.width, roi.height});
  report["grounding"] = {
      {"input_size", grounding_size},
      {"person_core_prob", kPersonCoreProb},
      {"movable_prob", kMovableProb},
      {"mirror_prob", kMirrorProb},
      {"sky_prob", kSkyProb},
      {"rim_person_seed_prob", kRimPersonSeedProb},
      {"rim_person_weak_prob", kRimPersonWeakProb},
      {"interior_attach_prob", kInteriorAttachProb},
      {"transient_margin_px", kTransientMarginRadius},
      {"rois", roi_json},
      {"person_frames", stats.person_frames},
      {"movable_images", stats.movable_images},
      {"mirror_images", stats.mirror_images},
      {"rim_grown_pixels", stats.rim_grown_pixels},
      {"interior_grown_pixels", stats.interior_grown_pixels},
      {"rim_temporal_filled_frames", stats.rim_temporal_filled_frames},
      {"accessory_bridges", stats.accessory_bridges},
      {"filled_pockets", stats.filled_pockets},
      {"images_with_sky", stats.sky_images}};
  return report;
}
Json MakeFeatures(const Scene& scene, const fs::path& work, const fs::path& root) {
  const auto started = Clock::now();
  FrontendTiming timing;
  std::vector<Exposure> pending;
  for (const auto& record : scene.images) {
    const auto path = FeaturePath(work, record.id);
    if (fs::exists(path)) {
      const auto f = ReadFeatures(path);
      if (f.image != record.id)
        throw std::runtime_error("Feature identity differs");
      ++timing.reused;
    } else
      pending.push_back(record);
  }
  const std::array<Rect, 2> rois{FeatureRoi(scene.cameras[0], scene.cameras[0].Mask()),
                                 FeatureRoi(scene.cameras[1], scene.cameras[1].Mask())};
  auto feature_report = [&](Models* used_models) {
    auto report = timing.Report(started, used_models);
    Json roi_json = Json::array();
    for (const auto& roi : rois)
      roi_json.push_back({roi.x, roi.y, roi.width, roi.height});
    report["feature_rois"] = std::move(roi_json);
    return report;
  };
  if (pending.empty())
    return feature_report(nullptr);
  Models models(root);
  ImagePreprocessor pixels(models.Stream());
  KeypointDetector keypoint_detector;
  const std::array<std::array<int, 2>, 2> det_sizes{
      models.DetectorSize(rois[0].width, rois[0].height),
      models.DetectorSize(rois[1].width, rois[1].height)};
  // Group by camera when L/R detector input shapes differ so TRT avoids per-frame shape reallocs.
  if (det_sizes[0] != det_sizes[1]) {
    std::stable_sort(pending.begin(), pending.end(),
                     [](const Exposure& a, const Exposure& b) { return a.camera < b.camera; });
  }
  ImageReader reader(pending, work, 0, rois, {}, det_sizes);
  WriterPool writer(std::clamp(ActiveHardwareProfile().AutoWorkers(), 2, 32));
  std::shared_ptr<HostBuffer> in_flight_pinned;
  std::shared_ptr<DeviceBuffer> in_flight_dev_rgb;
  std::unique_ptr<NvJpegPool::SlotGuard> in_flight_slot;
  constexpr size_t kMaxFeatColors = 3072u;
  DeviceBuffer d_sample_xy(kMaxFeatColors * 2u * sizeof(int));
  DeviceBuffer d_sample_rgb(kMaxFeatColors * 3u);
  std::vector<int> h_sample_xy;
  std::vector<uint8_t> h_sample_rgb;
  h_sample_xy.reserve(kMaxFeatColors * 2u);
  h_sample_rgb.reserve(kMaxFeatColors * 3u);
  struct FeatureStreamGuard {
    StreamHandle stream;
    ~FeatureStreamGuard() {
      try {
        SynchronizeStream(stream);
      } catch (...) {
      }
    }
  } stream_guard{models.Stream()};
  for (const auto& record : pending) {
    const auto& camera = scene.cameras[record.camera];
    const Rect& roi = rois[record.camera];
    const auto size = det_sizes[record.camera];
    const int width = size[0], height = size[1];
    auto phase = Clock::now();
    auto image = reader.Next();
    timing.wait += Seconds(phase);
    timing.decode += image.decode;
    timing.preprocess += image.preprocess;
    phase = Clock::now();
    const uint8_t* active_d_rgb = nullptr;
    if (image.d_feat_rgb) {
      in_flight_dev_rgb = image.d_feat_rgb;
      active_d_rgb = static_cast<const uint8_t*>(in_flight_dev_rgb->data);
      pixels.AttachDeviceRgb(active_d_rgb, image.rgb_width, image.rgb_height);
    } else if (image.nvjpeg_slot && image.d_raw_rgb) {
      in_flight_slot = std::move(image.nvjpeg_slot);
      active_d_rgb = image.d_raw_rgb;
      pixels.AttachDeviceRgb(active_d_rgb, image.rgb_width, image.rgb_height);
    } else {
      in_flight_pinned = image.pinned_rgb;
      pixels.UploadPinned(image.pinned_rgb->data, image.rgb_width, image.rgb_height);
    }
    const auto detected = models.Predict("detector", {pixels.Normalize(width, height)}, true)[0];
    const auto raw = keypoint_detector.Detect(detected, width, height, 12288, models.Stream(),
                                              image.det_mask.bytes.data());
    timing.gpu_pipeline += Seconds(phase);
    phase = Clock::now();
    std::vector<std::array<float, 3>> candidates;
    const double radius = camera.Radius();
    for (const auto& point : raw) {
      const float x = roi.x + (point[0] + 1) * .5f * roi.width,
                  y = roi.y + (point[1] + 1) * .5f * roi.height;
      const int rx = int(x) - roi.x, ry = int(y) - roi.y;
      const double dx = (x - camera.params[2]) / camera.params[0],
                   dy = (y - camera.params[3]) / camera.params[1];
      if (rx >= 0 && ry >= 0 && rx < roi.width && ry < roi.height && x >= 0 && y >= 0 &&
          x < camera.width && y < camera.height && dx * dx + dy * dy <= radius * radius) {
        const uint8_t mv = image.mask.At<uint8_t>(ry, rx);
        if (mv == 255 || mv == 64)
          candidates.push_back({x, y, point[2]});
      }
    }
    const auto selected = Select(candidates, roi);
    if (selected.size() < 32)
      throw std::runtime_error("Too few static features: " + record.name);
    FeatureSet f;
    f.image = record.id;
    f.pixels.reserve(selected.size());
    f.normalized.reserve(selected.size());
    f.scores.reserve(selected.size());
    f.colors.reserve(selected.size());
    if (active_d_rgb) {
      h_sample_xy.clear();
      for (size_t i : selected) {
        const auto& p = candidates[i];
        const int rx = int(p[0]) - roi.x, ry = int(p[1]) - roi.y;
        f.pixels.push_back({p[0], p[1]});
        f.normalized.push_back(
            {2 * (p[0] - roi.x) / roi.width - 1, 2 * (p[1] - roi.y) / roi.height - 1});
        f.scores.push_back(p[2]);
        h_sample_xy.push_back(rx);
        h_sample_xy.push_back(ry);
      }
      const int n_pts = int(selected.size());
      h_sample_rgb.resize(size_t(n_pts) * 3u);
      CopyH2DAsync(d_sample_xy.data, h_sample_xy.data(), size_t(n_pts) * 2u * sizeof(int),
                   models.Stream());
      LaunchSampleRgbPointsCuda(active_d_rgb, image.rgb_width, image.rgb_height,
                                static_cast<const int*>(d_sample_xy.data), n_pts,
                                static_cast<uint8_t*>(d_sample_rgb.data), models.Stream());
      CopyD2HAsync(h_sample_rgb.data(), d_sample_rgb.data, size_t(n_pts) * 3u, models.Stream());
      SynchronizeStream(models.Stream());
      for (int i = 0; i < n_pts; ++i)
        f.colors.push_back({h_sample_rgb[size_t(i) * 3u + 0], h_sample_rgb[size_t(i) * 3u + 1],
                            h_sample_rgb[size_t(i) * 3u + 2]});
    } else {
      const auto* rgb_ptr = static_cast<const uint8_t*>(image.pinned_rgb->data);
      const size_t rgb_stride = size_t(image.rgb_width) * 3;
      for (size_t i : selected) {
        const auto& p = candidates[i];
        const int rx = int(p[0]) - roi.x, ry = int(p[1]) - roi.y;
        f.pixels.push_back({p[0], p[1]});
        f.normalized.push_back(
            {2 * (p[0] - roi.x) / roi.width - 1, 2 * (p[1] - roi.y) / roi.height - 1});
        f.scores.push_back(p[2]);
        const uint8_t* px = rgb_ptr + size_t(ry) * rgb_stride + size_t(rx) * 3;
        f.colors.push_back({px[0], px[1], px[2]});
      }
      pixels.WaitUpload();
      in_flight_pinned.reset();
      reader.RecyclePinned(std::move(image.pinned_rgb));
    }
    timing.postprocess += Seconds(phase);
    phase = Clock::now();
    auto description = models.Predict(
        "descriptor", {pixels.Normalize(784, 784),
                       Tensor::Float({1, int64_t(selected.size()), 2}, f.normalized[0].data(),
                                     selected.size() * 2)})[0];
    if (description.shape != std::vector<int64_t>{1, int64_t(selected.size()), 256})
      throw std::runtime_error("Unexpected descriptor output dimensions");
    if (active_d_rgb) {
      SynchronizeStream(models.Stream());
      in_flight_dev_rgb.reset();
      reader.RecycleDevice(std::move(image.d_feat_rgb));
    }
    in_flight_slot.reset();
    timing.gpu_pipeline += Seconds(phase);
    const auto path = FeaturePath(work, record.id);
    const size_t n_sel = selected.size();
    writer.Submit([path, f = std::move(f), description = std::move(description), n_sel]() mutable {
      f.descriptors.assign(description.Floats(), description.Floats() + description.Count());
      std::array<double, 256> mean{};
      for (size_t k = 0; k < n_sel; ++k)
        for (int d = 0; d < 256; ++d)
          mean[d] += f.descriptors[k * 256 + d];
      double norm = 0;
      for (double x : mean)
        norm += x * x;
      norm = std::max(1e-12, std::sqrt(norm));
      for (int d = 0; d < 256; ++d)
        f.retrieval[d] = float(mean[d] / norm);
      WriteFeatures(path, f);
    });
    ++timing.computed;
    if (record.id % 16 == 0)
      Log("Features " + std::to_string(record.id + 1) + "/" + std::to_string(scene.images.size()));
  }
  writer.Finish();
  timing.nvjpeg_decoded = reader.GpuDecoded();
  timing.cpu_fallback_decoded = reader.CpuFallbackDecoded();
  timing.write = writer.seconds;
  return feature_report(&models);
}
namespace {
// Pairs to match: the cached ones, per-lens near exposures, closest cross-lens exposures,
// navigation revisits and descriptor retrieval over several exposure distances. Repair adds dense
// edges for the requested images only.
std::set<std::pair<uint32_t, uint32_t>> CandidatePairs(const Scene& scene, const fs::path& work,
                                                       const std::set<uint32_t>& repair,
                                                       size_t& navigation_added_pairs) {
  const uint32_t n = uint32_t(scene.images.size());
  const int cp_workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  Eigen::Matrix<float, Eigen::Dynamic, 256, Eigen::RowMajor> retrieval_mat(n, 256);
  ParallelFor(n, cp_workers, 16, [&](size_t id) {
    const auto r = ReadFeatureRetrieval(FeaturePath(work, uint32_t(id)));
    std::copy_n(r.data(), 256, retrieval_mat.row(Eigen::Index(id)).data());
  });
  std::array<std::vector<uint32_t>, 2> lens_images;
  std::vector<size_t> lens_rank(n, 0);
  for (uint32_t id = 0; id < n; ++id) {
    const uint32_t cam = scene.images[id].camera;
    lens_rank[id] = lens_images.at(cam).size();
    lens_images.at(cam).push_back(id);
  }
  std::set<std::pair<uint32_t, uint32_t>> pairs;
  const auto positions = NavigationPositions(scene);
  const auto velocities = NavigationVelocities(scene);
  navigation_added_pairs = 0;
  auto add = [&](uint32_t a, uint32_t b) {
    if (a != b)
      pairs.emplace(std::min(a, b), std::max(a, b));
  };
  if (fs::exists(work / "cache/pairs.json")) {
    const auto previous = ReadJson(work / "cache/pairs.json");
    for (const auto& p : previous.at("pairs"))
      add(p[0], p[1]);
  }

  // 3D spatial grid (cell size 20 m) accelerates radius <= 20 m candidate lookup from O(N^2) to
  // O(N * k) with identical candidate sets.
  struct CellKey {
    int x, y, z;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const {
      uint64_t h = uint64_t(uint32_t(k.x)) * 73856093ULL ^
                   uint64_t(uint32_t(k.y)) * 19349663ULL ^
                   uint64_t(uint32_t(k.z)) * 83492791ULL;
      return size_t(h ^ (h >> 33));
    }
  };
  constexpr double kGridCell = 20.0;
  std::unordered_map<CellKey, std::vector<uint32_t>, CellHash> spatial_grid;
  spatial_grid.reserve(size_t(n));
  auto cell_of = [&](const Eigen::Vector3d& p) -> CellKey {
    return {int(std::floor(p.x() / kGridCell)), int(std::floor(p.y() / kGridCell)),
            int(std::floor(p.z() / kGridCell))};
  };
  for (uint32_t id = 0; id < n; ++id)
    spatial_grid[cell_of(positions[id])].push_back(id);

  // Precompute per-image independent candidate lists in parallel; merge sequentially in id order
  // so symmetric pair suppression matches the sequential order bit-for-bit.
  struct PerImageCandidates {
    std::vector<uint32_t> temporal_and_cross;
    std::vector<uint32_t> nav_revisit;
    std::vector<std::pair<double, uint32_t>> loop_options, mid_options;
    std::vector<uint32_t> repair_selected;
  };
  std::vector<PerImageCandidates> per_image(n);
  ParallelFor(n, cp_workers, 8, [&](size_t idx_id) {
    const uint32_t id = uint32_t(idx_id);
    if (!repair.empty() && !repair.count(id))
      return;
    auto& out = per_image[id];
    const uint32_t cam = scene.images[id].camera;
    const auto& same = lens_images.at(cam);
    const size_t rank = lens_rank[id], same_span = repair.empty() ? 8 : 24;
    for (size_t idx = rank > same_span ? rank - same_span : 0;
         idx < std::min(same.size(), rank + same_span + 1); ++idx) {
      const size_t step = rank > idx ? rank - idx : idx - rank;
      if (step == 0)
        continue;
      if (repair.empty() &&
          ((step > 5 && step != 8) ||
           (positions[id] - positions[same[idx]]).squaredNorm() > 15. * 15.))
        continue;
      out.temporal_and_cross.push_back(same[idx]);
    }
    const auto& opposite = lens_images.at(1 - cam);
    const double max_dt = repair.empty() ? 2.5 : 12.0;
    std::vector<std::pair<double, uint32_t>> cross;
    for (uint32_t k : opposite) {
      const double abs_dt = std::abs(ExposureDeltaSeconds(scene.images[id], scene.images[k]));
      if (abs_dt > max_dt)
        continue;
      if (repair.empty() && (positions[id] - positions[k]).squaredNorm() > 15. * 15.)
        continue;
      cross.emplace_back(abs_dt, k);
    }
    std::sort(cross.begin(), cross.end());
    for (size_t i = 0; i < std::min<size_t>(repair.empty() ? 4 : 12, cross.size()); ++i)
      out.temporal_and_cross.push_back(cross[i].second);

    // Gather all images within 20 m (covers both <= 5 m nav revisits and <= 20 m retrieval).
    std::vector<uint32_t> nearby_20m;
    const CellKey ck = cell_of(positions[id]);
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const auto it = spatial_grid.find({ck.x + dx, ck.y + dy, ck.z + dz});
          if (it == spatial_grid.end())
            continue;
          for (const uint32_t j : it->second)
            if ((positions[id] - positions[j]).squaredNorm() <= 20. * 20.)
              nearby_20m.push_back(j);
        }
    std::sort(nearby_20m.begin(), nearby_20m.end());

    // Navigation revisit candidates (identical criteria to NavigationRevisitCandidates).
    {
      constexpr double same_radius_m = 5., cross_radius_m = 4., minimum_seconds = 10.;
      constexpr size_t maximum_candidates = 6, maximum_cross_candidates = 2;
      std::vector<std::pair<double, uint32_t>> same_nearby, cross_nearby;
      const auto& exposure = scene.images[id];
      for (const uint32_t other_id : nearby_20m) {
        const auto& other = scene.images[other_id];
        const double seconds = ExposureDeltaSeconds(exposure, other);
        if (std::abs(seconds) <= minimum_seconds)
          continue;
        const double squared_distance = (positions[id] - positions[other_id]).squaredNorm();
        if (other.camera == exposure.camera) {
          if (squared_distance <= same_radius_m * same_radius_m &&
              !FacesAway(scene, velocities, id, other_id))
            same_nearby.emplace_back(squared_distance, other_id);
        } else if (squared_distance <= cross_radius_m * cross_radius_m) {
          cross_nearby.emplace_back(squared_distance, other_id);
        }
      }
      std::sort(same_nearby.begin(), same_nearby.end());
      std::sort(cross_nearby.begin(), cross_nearby.end());
      auto select_diverse = [&](const std::vector<std::pair<double, uint32_t>>& nearby,
                                size_t cap) {
        std::vector<uint32_t> chosen;
        auto pick_pass = [&](double min_dt, bool check_dist) {
          for (const auto& entry : nearby) {
            if (chosen.size() >= cap)
              break;
            const uint32_t cid = entry.second;
            if (std::find(chosen.begin(), chosen.end(), cid) != chosen.end())
              continue;
            const auto& candidate = scene.images[cid];
            const bool duplicate = std::any_of(chosen.begin(), chosen.end(), [&](uint32_t prev_id) {
              const double dt = std::abs(ExposureDeltaSeconds(candidate, scene.images[prev_id]));
              return dt < min_dt ||
                     (check_dist && (positions[cid] - positions[prev_id]).squaredNorm() < 1.);
            });
            if (!duplicate)
              chosen.push_back(cid);
          }
        };
        pick_pass(12., false);
        pick_pass(2.5, true);
        out.nav_revisit.insert(out.nav_revisit.end(), chosen.begin(), chosen.end());
      };
      select_diverse(same_nearby, maximum_candidates - 1);
      if (out.nav_revisit.size() < maximum_candidates)
        select_diverse(
            cross_nearby,
            std::min(maximum_cross_candidates, maximum_candidates - out.nav_revisit.size()));
    }

    if (repair.empty()) {
      const auto row_id = retrieval_mat.row(Eigen::Index(id));
      for (const uint32_t j : nearby_20m) {
        const bool same_cam = cam == scene.images[j].camera;
        const size_t same_step =
            lens_rank[id] > lens_rank[j] ? lens_rank[id] - lens_rank[j] : lens_rank[j] - lens_rank[id];
        const double abs_dt = std::abs(ExposureDeltaSeconds(scene.images[id], scene.images[j]));
        if ((same_cam ? (same_step <= 5 || same_step == 8) : abs_dt <= 2.5) ||
            (abs_dt > 10. && FacesAway(scene, velocities, id, j)))
          continue;
        const double similarity = double(retrieval_mat.row(Eigen::Index(j)).dot(row_id));
        (abs_dt > 30. ? out.loop_options : out.mid_options).emplace_back(similarity, j);
      }
      std::sort(out.loop_options.rbegin(), out.loop_options.rend());
      std::sort(out.mid_options.rbegin(), out.mid_options.rend());
    } else {
      const Eigen::VectorXf sims = retrieval_mat * retrieval_mat.row(Eigen::Index(id)).transpose();
      for (const auto range : std::vector<std::array<size_t, 2>>{{6, 24}, {24, 80}, {80, n}}) {
        std::vector<std::pair<double, uint32_t>> options;
        for (uint32_t j = 0; j < n; ++j) {
          const bool same_cam = cam == scene.images[j].camera;
          const size_t same_step = lens_rank[id] > lens_rank[j] ? lens_rank[id] - lens_rank[j]
                                                                 : lens_rank[j] - lens_rank[id];
          const size_t distance = same_cam ? same_step : size_t(id > j ? id - j : j - id) / 2;
          const double abs_dt = std::abs(ExposureDeltaSeconds(scene.images[id], scene.images[j]));
          if (distance < range[0] || distance >= range[1] ||
              (abs_dt > 10. && FacesAway(scene, velocities, id, j)))
            continue;
          const double similarity = double(sims[j]);
          options.emplace_back(similarity, j);
        }
        std::sort(options.rbegin(), options.rend());
        for (size_t k = 0; k < std::min<size_t>(12, options.size()); ++k)
          out.repair_selected.push_back(options[k].second);
      }
    }
  });

  for (uint32_t id = 0; id < n; ++id) {
    if (!repair.empty() && !repair.count(id))
      continue;
    const auto& out = per_image[id];
    for (const uint32_t j : out.temporal_and_cross)
      add(id, j);
    for (const uint32_t candidate : out.nav_revisit) {
      const auto before = pairs.size();
      add(id, candidate);
      navigation_added_pairs += pairs.size() - before;
    }
    if (repair.empty()) {
      auto top8_unused = [&](const std::vector<std::pair<double, uint32_t>>& src) {
        std::vector<uint32_t> avail;
        avail.reserve(8);
        for (const auto& entry : src) {
          if (avail.size() >= 8)
            break;
          const uint32_t j = entry.second;
          if (!pairs.count({std::min(id, j), std::max(id, j)}))
            avail.push_back(j);
        }
        return avail;
      };
      const auto loop_avail = top8_unused(out.loop_options);
      const auto mid_avail = top8_unused(out.mid_options);
      std::vector<uint32_t> selected;
      auto pick_from = [&](const std::vector<uint32_t>& options, size_t target_total) {
        for (size_t k = 0; k < options.size() && selected.size() < target_total; ++k) {
          const auto j = options[k];
          if (std::find(selected.begin(), selected.end(), j) != selected.end())
            continue;
          const auto& candidate = scene.images[j];
          const bool duplicate = std::any_of(selected.begin(), selected.end(), [&](uint32_t p) {
            const auto& previous = scene.images[p];
            const double seconds = ExposureDeltaSeconds(candidate, previous);
            return candidate.camera == previous.camera && std::abs(seconds) < 2.;
          });
          if (duplicate)
            continue;
          selected.push_back(j);
          add(id, j);
        }
      };
      pick_from(loop_avail, 2);
      pick_from(mid_avail, 3);
      pick_from(loop_avail, 3);
    } else {
      for (const uint32_t j : out.repair_selected)
        add(id, j);
    }
  }
  return pairs;
}
}  // namespace
Json MakeMatches(const Scene& scene, const fs::path& work, const fs::path& root,
                 const std::set<uint32_t>& repair) {
  const auto started = Clock::now();
  FrontendTiming timing;
  const uint32_t n = uint32_t(scene.images.size());
  size_t navigation_added_pairs;
  const auto pairs = CandidatePairs(scene, work, repair, navigation_added_pairs);
  const auto archive_path = MatchesPath(work);
  const auto existing = IndexMatchArchive(archive_path, true);
  std::vector<std::pair<uint32_t, uint32_t>> pending;
  for (const auto& [a, b] : pairs) {
    if (existing.count({a, b}))
      ++timing.reused;
    else
      pending.emplace_back(a, b);
  }
  Json report;
  if (!pending.empty()) {
    std::sort(pending.begin(), pending.end(), [](const auto& lhs, const auto& rhs) {
      constexpr uint32_t Tile = 32;
      const uint32_t la = lhs.first / Tile, ra = rhs.first / Tile;
      if (la != ra)
        return la < ra;
      const uint32_t lb = lhs.second / Tile, rb = rhs.second / Tile;
      if (lb != rb)
        return (la & 1u) ? (lb > rb) : (lb < rb);
      return lhs < rhs;
    });
    Models models(root);
    FeatureCache cache(work, scene.images.size());
    ArchiveWriterQueue writer(archive_path);
    const HardwareProfile hw = RefreshHardwareProfile();
    int max_batch = std::max(1, models.MaxBatch("matcher"));
    if (max_batch > 1) {
      const uint64_t budget = hw.GpuCacheBudgetBytes(1536ULL << 20);
      constexpr uint64_t kEstBytesPerBatchSlot = 384ULL << 20;
      const int fit_batch = std::max(1, int(budget / kEstBytesPerBatchSlot));
      max_batch = std::min(max_batch, fit_batch);
    }
    cache.EnsureMinCapacity(size_t(max_batch) * 4 + 16);
    constexpr int64_t capacity = 3072;
    constexpr size_t kKpBytes = size_t(capacity) * 2 * sizeof(float);
    constexpr size_t kDescBytes = size_t(capacity) * 256 * sizeof(float);
    constexpr size_t kMaskBytes = size_t(capacity) * sizeof(float);
    std::array<std::array<std::shared_ptr<DeviceBuffer>, 6>, 2> batch_bufs;
    if (max_batch > 1) {
      const size_t b = size_t(max_batch);
      for (size_t slot = 0; slot < 2; ++slot) {
        batch_bufs[slot][0] = std::make_shared<DeviceBuffer>(b * kKpBytes);
        batch_bufs[slot][1] = std::make_shared<DeviceBuffer>(b * kKpBytes);
        batch_bufs[slot][2] = std::make_shared<DeviceBuffer>(b * kDescBytes);
        batch_bufs[slot][3] = std::make_shared<DeviceBuffer>(b * kDescBytes);
        batch_bufs[slot][4] = std::make_shared<DeviceBuffer>(b * kMaskBytes);
        batch_bufs[slot][5] = std::make_shared<DeviceBuffer>(b * kMaskBytes);
      }
    }
    struct InFlightBatch {
      bool active = false;
      size_t start_index = 0;
      size_t count = 0;
      std::vector<size_t> na_list, nb_list;
      std::vector<Tensor> output;
      ComputeEvent done;
    };
    std::array<InFlightBatch, 2> in_flight;
    const auto stream = models.Stream();
    struct MatcherStreamGuard {
      StreamHandle stream;
      ~MatcherStreamGuard() {
        try {
          SynchronizeStream(stream);
        } catch (...) {
        }
      }
    } stream_guard{stream};

    auto drain_slot = [&](size_t slot) {
      auto& fb = in_flight[slot];
      if (!fb.active)
        return;
      auto phase_wait = Clock::now();
      fb.done.Synchronize();
      timing.gpu_pipeline += Seconds(phase_wait);
      auto phase = Clock::now();
      const int64_t bn = int64_t(fb.count);
      if (fb.output.size() != 2 || fb.output[0].shape != std::vector<int64_t>{bn, capacity} ||
          fb.output[1].shape != std::vector<int64_t>{bn, capacity})
        throw std::runtime_error("Unexpected batched matcher outputs");
      const float* confs = fb.output[1].Floats();
      for (size_t bi = 0; bi < fb.count; ++bi) {
        const auto [a, b] = pending[fb.start_index + bi];
        const size_t na = fb.na_list[bi], nb = fb.nb_list[bi];
        const size_t base = bi * size_t(capacity);
        MatchSet m{a, b, {}};
        for (uint32_t k = 0; k < uint32_t(na); ++k) {
          const auto j = fb.output[0].Index(base + k);
          if (j >= 0) {
            if (j >= int64_t(nb))
              throw std::runtime_error("Matcher returned invalid feature index");
            m.matches.push_back({k, uint32_t(j), confs[base + k]});
          }
        }
        writer.Submit(std::move(m));
      }
      fb.output.clear();
      fb.active = false;
      timing.postprocess += Seconds(phase);
    };

    size_t batch_seq = 0;
    for (size_t index = 0; index < pending.size();) {
      const size_t batch = std::min<size_t>(size_t(max_batch), pending.size() - index);
      for (size_t next = index + batch; next < std::min(pending.size(), index + batch + 8); ++next) {
        cache.Prefetch(pending[next].first);
        cache.Prefetch(pending[next].second);
      }
      if (batch == 1) {
        drain_slot(batch_seq & 1);
        drain_slot((batch_seq ^ 1) & 1);
        const auto [a, b] = pending[index];
        const auto& fa = cache.Get(a, stream);
        const auto& fb = cache.Get(b, stream);
        const auto na = int64_t(fa.count), nb = int64_t(fb.count);
        auto phase = Clock::now();
        const auto output = models.Predict("matcher", {fa.keypoints, fb.keypoints, fa.descriptors,
                                                       fb.descriptors, fa.mask, fb.mask});
        timing.gpu_pipeline += Seconds(phase);
        phase = Clock::now();
        if (output.size() != 2 || output[0].Count() != size_t(capacity) ||
            output[1].Count() != size_t(capacity))
          throw std::runtime_error("Unexpected matcher outputs");
        MatchSet m{a, b, {}};
        for (uint32_t k = 0; k < uint32_t(na); ++k) {
          const auto j = output[0].Index(k);
          if (j >= 0) {
            if (j >= nb)
              throw std::runtime_error("Matcher returned invalid feature index");
            m.matches.push_back({k, uint32_t(j), output[1].Floats()[k]});
          }
        }
        timing.postprocess += Seconds(phase);
        writer.Submit(std::move(m));
      } else {
        const size_t slot = batch_seq & 1;
        // Drain this slot before reusing its input buffers; previous slot keeps running on GPU.
        drain_slot(slot);
        auto& cur = in_flight[slot];
        cur.start_index = index;
        cur.count = batch;
        cur.na_list.resize(batch);
        cur.nb_list.resize(batch);
        auto phase_copy = Clock::now();
        for (size_t bi = 0; bi < batch; ++bi) {
          const auto [a, b] = pending[index + bi];
          const auto& fa = cache.Get(a, stream);
          const auto& fb = cache.Get(b, stream);
          cur.na_list[bi] = fa.count;
          cur.nb_list[bi] = fb.count;
          auto copy_slot = [&](const std::shared_ptr<DeviceBuffer>& dst,
                               const std::shared_ptr<DeviceBuffer>& src, size_t bytes) {
            CopyD2DAsync(static_cast<uint8_t*>(dst->data) + bi * bytes, src->data, bytes, stream);
          };
          copy_slot(batch_bufs[slot][0], fa.keypoints.device, kKpBytes);
          copy_slot(batch_bufs[slot][1], fb.keypoints.device, kKpBytes);
          copy_slot(batch_bufs[slot][2], fa.descriptors.device, kDescBytes);
          copy_slot(batch_bufs[slot][3], fb.descriptors.device, kDescBytes);
          copy_slot(batch_bufs[slot][4], fa.mask.device, kMaskBytes);
          copy_slot(batch_bufs[slot][5], fb.mask.device, kMaskBytes);
        }
        auto make_tensor = [&](int buf_idx, std::vector<int64_t> shape) {
          Tensor t;
          t.shape = std::move(shape);
          t.type = 0;
          t.device = batch_bufs[slot][buf_idx];
          return t;
        };
        const int64_t bn = int64_t(batch);
        cur.output = models.Predict(
            "matcher",
            {make_tensor(0, {bn, capacity, 2}), make_tensor(1, {bn, capacity, 2}),
             make_tensor(2, {bn, capacity, 256}), make_tensor(3, {bn, capacity, 256}),
             make_tensor(4, {bn, capacity}), make_tensor(5, {bn, capacity})},
            false, &cur.done);
        cur.active = true;
        timing.gpu_pipeline += Seconds(phase_copy);
        ++batch_seq;
      }
      const size_t prev_bucket = index / 500;
      index += batch;
      timing.computed += batch;
      if (index / 500 > prev_bucket)
        Log("Matches " + std::to_string(index) + "/" + std::to_string(pending.size()));
    }
    drain_slot(batch_seq & 1);
    drain_slot((batch_seq ^ 1) & 1);
    writer.Finish();
    timing.write = writer.seconds;
    timing.decode = cache.read_seconds;
    timing.wait = cache.wait_seconds;
    timing.preprocess = cache.upload_seconds;
    report = timing.Report(started, &models);
    report["matcher_max_batch"] = max_batch;
  } else {
    if (!fs::exists(archive_path))
      MatchArchiveWriter(archive_path).Flush();
    report = timing.Report(started);
  }
  Json list = Json::array();
  std::vector<double> degrees(n, 0);
  for (const auto& [a, b] : pairs) {
    list.push_back({a, b});
    ++degrees[a];
    ++degrees[b];
  }
  WriteJson(work / "cache/pairs.json", {{"pairs", list}});
  report["pairs"] = pairs.size();
  report["navigation_added_pairs"] = navigation_added_pairs;
  report["pair_degree"] = Statistics(degrees);
  report["pair_degree"]["minimum"] = *std::min_element(degrees.begin(), degrees.end());
  report["repair_images"] = repair;
  return report;
}
}  // namespace geosun
